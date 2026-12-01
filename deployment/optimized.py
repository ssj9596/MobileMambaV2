"""CUDA inference forwards used by the released deployment entrypoint.

Adapted from scripts/benchmark/inference_optimized_forward.py in the research
implementation. Bindings are per model instance; training and non-CUDA calls
retain the original forward. The state-space scan remains upstream Mamba2.
"""
from types import MethodType

import torch
import torch.nn.functional as F
from einops import rearrange


def _unsupported_mamba_reason(module):
    if not module.rmsnorm:
        return 'rmsnorm_disabled'
    if module.k_group != 2:
        return 'requires_two_directions'
    if module.ngroups != 1:
        return 'requires_single_scan_group'
    if module.stem_mode not in ('conv2d_bn', 'conv1x1', 'linear'):
        return 'unsupported_projection'
    if getattr(module.norm, 'group_size', None) not in (None, module.d_inner):
        return 'requires_single_norm_group'
    if getattr(module.norm, 'bias', None) is not None:
        return 'norm_bias_not_supported'
    return None



def _mamba_inference_forward(module, x, scan, merge_and_norm):
    input_was_channel_first = module.channel_first
    if not input_was_channel_first:
        x = x.permute(0, 3, 1, 2).contiguous()
    batch_size, _, height, width = x.shape
    seqlen = height * width
    branches = module.k_group

    if module.stem_mode == 'linear':
        x_lc = x.flatten(2).transpose(1, 2)
        projected = module.in_proj(x_lc).transpose(1, 2).reshape(
            batch_size, module.d_inner + module.pre_scan_dim, height, width)
    else:
        projected = module.in_proj(x)
    gate, scan_feat = projected.split([module.d_inner, module.pre_scan_dim], dim=1)
    scan_feat = module.act(module.conv2d(scan_feat))

    flat = scan_feat.flatten(2)
    scanned = torch.stack([flat, flat.flip(dims=[-1])], dim=1).contiguous()
    scan_params = F.conv1d(
        scanned.view(batch_size, branches * module.pre_scan_dim, seqlen),
        module.scan_proj_weight.view(branches * module.scan_param_dim, module.pre_scan_dim, 1),
        groups=branches)
    scan_params = scan_params.view(batch_size, branches, module.scan_param_dim, seqlen)
    x_raw = scanned[:, :, :module.d_inner, :]
    B_raw, C_raw, dt_raw = torch.split(
        scan_params, [module.ngroups * module.d_state, module.ngroups * module.d_state, module.nheads], dim=2)
    # Keep the sensitive state exponential in FP32; activations remain native dtype.
    A = -torch.exp(module.A_log.float())

    # Keep both directions in one SSD call, exactly as the original forward.
    x_par = rearrange(x_raw, 'b k d l -> b l (k d)')
    x_par = rearrange(x_par, 'b l (kh p) -> b l kh p', p=module.headdim)
    dt_par = rearrange(dt_raw, 'b k h l -> b l (k h)')
    B_par = rearrange(B_raw, 'b k (g n) l -> b l (k g) n', g=module.ngroups)
    C_par = rearrange(C_raw, 'b k (g n) l -> b l (k g) n', g=module.ngroups)
    A_par = rearrange(A, 'k h -> (k h)')
    D_par = rearrange(module.D, 'k h -> (k h)')
    dt_bias_par = rearrange(module.dt_bias, 'k h -> (k h)')
    scan_output = scan(
        x_par, dt_par, A_par, B_par, C_par,
        chunk_size=module.chunk_size, D=D_par, z=None,
        dt_bias=dt_bias_par, dt_softplus=True)

    y = merge_and_norm(module, scan_output, gate)
    if module.stem_mode == 'linear':
        y_lc = y.to(dtype=gate.dtype).flatten(2).transpose(1, 2)
        out = module.out_proj(y_lc).transpose(1, 2).reshape(
            batch_size, module.d_model, height, width)
    else:
        out = module.out_proj(y.to(dtype=gate.dtype))
    if not input_was_channel_first:
        out = out.permute(0, 2, 3, 1).contiguous()
    return out


def _native_attention_forward(module, x):
    batch, length, channels = x.shape
    qkv = module.qkv(x).reshape(batch, length, 3, module.num_heads, module.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q, k = module.q_norm(q), module.k_norm(k)
    if module.fused_attn:
        # SDPA applies dropout even in eval unless dropout_p is explicitly zero.
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
    else:
        attention = (q * module.scale) @ k.transpose(-2, -1)
        attention = module.attn_drop(attention.softmax(dim=-1))
        y = attention @ v
    y = y.transpose(1, 2).reshape(batch, length, channels)
    return module.proj_drop(module.proj(y))


def _require_no_grad():
    if torch.is_grad_enabled():
        raise RuntimeError('Optimized evaluation requires torch.no_grad() or torch.inference_mode(); training uses the original forward.')



def _bind_mamba(module, scan, merge_and_norm):
    original = module.forward.__func__

    def forward(self, x):
        if self.training or not x.is_cuda:
            return original(self, x)
        _require_no_grad()
        return _mamba_inference_forward(self, x, scan, merge_and_norm)

    module.forward = MethodType(forward, module)


def _bind_attention(module):
    original = module.forward.__func__

    def forward(self, x):
        if self.training or not x.is_cuda:
            return original(self, x)
        _require_no_grad()
        return _native_attention_forward(self, x)

    module.forward = MethodType(forward, module)


def apply_inference_optimizations(model):
    """Enable fused direction-merge/RMSNorm and native-dtype attention.

    The merge kernel supports the released two-direction, single-group gated
    RMSNorm configuration. Unsupported instances raise before any binding is
    changed. Parameters, buffers, state-dict keys, and class methods are intact.
    """
    from model.lib_mamba import mamba2_ss2d as implementation
    from model.mobilemambav2 import MambaVisionAttention
    from .fused_merge_norm import merge_norm

    mamba = [module for module in model.modules() if type(module) is implementation.Mamba2SS2D]
    attention = [module for module in model.modules() if type(module) is MambaVisionAttention]
    for module in mamba:
        reason = _unsupported_mamba_reason(module)
        if reason:
            raise ValueError(f'CUDA deployment optimization does not support this Mamba2 block: {reason}')
    if any(getattr(module, '_deployment_optimized', False) for module in mamba + attention):
        raise ValueError('Inference optimizations are already installed; load a fresh model')

    def merge_and_norm(module, scan_output, gate):
        return merge_norm(scan_output, gate, module.norm)

    for module in mamba:
        _bind_mamba(module, implementation.mamba_chunk_scan_combined, merge_and_norm)
        module._deployment_optimized = True
    for module in attention:
        _bind_attention(module)
        module._deployment_optimized = True
    return {'fused_merge_norm': len(mamba), 'native_attention': len(attention),
            'direction_merge_layout': 'BLC view', 'ssd': 'upstream Mamba2'}
