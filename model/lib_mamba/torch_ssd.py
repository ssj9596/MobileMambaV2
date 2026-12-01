"""Exact Mamba2 operators for CPU/MPS; CUDA keeps the upstream Triton kernels.

The chunked computation implements the SSD recurrence from
https://arxiv.org/abs/2405.21060, including its state, decay and skip terms.
It does not use the simplified operator employed for FLOPs tracing.
"""
import torch
from torch import nn
from torch.nn import functional as F


def torch_chunk_scan(x, dt, A, B, C, chunk_size, D=None, z=None,
                     dt_bias=None, dt_softplus=False):
    """Scan (batch, length, heads, head_dim), with grouped B/C parameters."""
    original_dtype = x.dtype
    batch, length, heads, head_dim = x.shape
    groups, state_dim = B.shape[-2:]
    if heads % groups or chunk_size <= 0:
        raise ValueError("heads must be divisible by groups; chunk_size must be positive")
    x, dt, A, B, C = (v.float() for v in (x, dt, A, B, C))
    if dt_bias is not None:
        dt = dt + dt_bias.float()
    if dt_softplus:
        dt = F.softplus(dt)
    B = B.repeat_interleave(heads // groups, dim=2)
    C = C.repeat_interleave(heads // groups, dim=2)
    state = x.new_zeros(batch, heads, head_dim, state_dim)
    outputs = []
    for start in range(0, length, chunk_size):
        stop = min(start + chunk_size, length)
        # Each chunk has (batch, heads, positions, channels).
        u = (x[:, start:stop] * dt[:, start:stop, :, None]).transpose(1, 2)
        b = B[:, start:stop].transpose(1, 2)
        c = C[:, start:stop].transpose(1, 2)
        a = (dt[:, start:stop] * A).transpose(1, 2)
        n = stop - start
        lower = torch.ones(n, n, dtype=torch.bool, device=x.device).tril(-1)
        # Sum a[j+1:i+1] without subtracting two long cumulative sums.
        intervals = a[..., :, None].expand(-1, -1, -1, n).masked_fill(~lower, 0)
        decay = intervals.cumsum(dim=-2).masked_fill(~lower.logical_or(
            torch.eye(n, dtype=torch.bool, device=x.device)), -torch.inf).exp()
        prefix = a.cumsum(dim=-1)
        within = ((c @ b.transpose(-1, -2)) * decay) @ u
        carried = (c @ state.transpose(-1, -2)) * prefix.exp()[..., None]
        outputs.append((within + carried).transpose(1, 2))
        end_decay = (prefix[..., -1:] - prefix).exp()
        state = state * prefix[..., -1:].exp()[..., None] + (
            u * end_decay[..., None]
        ).transpose(-1, -2) @ b
    y = torch.cat(outputs, dim=1)
    if D is not None:
        skip = D.float().reshape(1, 1, heads, -1)
        y = y + x * skip
    if z is not None:
        y = y * F.silu(z.float())
    return y.to(original_dtype)


def mamba_chunk_scan_combined(x, *args, **kwargs):
    if x.is_cuda:
        from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined as scan
        return scan(x, *args, **kwargs)
    return torch_chunk_scan(x, *args, **kwargs)


class RMSNormGated(nn.Module):
    """Checkpoint-compatible gated RMSNorm with device-specific execution."""
    def __init__(self, hidden_size, eps=1e-5, group_size=None,
                 norm_before_gate=True, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))
        self.register_parameter("bias", None)
        self.eps = eps
        self.group_size = group_size
        self.norm_before_gate = norm_before_gate

    def forward(self, x, z=None):
        if x.is_cuda:
            from mamba_ssm.ops.triton.layernorm_gated import rmsnorm_fn
            return rmsnorm_fn(x, self.weight, None, z=z, eps=self.eps,
                              group_size=self.group_size,
                              norm_before_gate=self.norm_before_gate)
        dtype, shape = x.dtype, x.shape
        x = x.float()
        if z is not None and not self.norm_before_gate:
            x = x * F.silu(z.float())
        grouped = x.reshape(*shape[:-1], -1, self.group_size or shape[-1])
        y = (grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + self.eps))
        y = y.reshape(shape) * self.weight.float()
        if z is not None and self.norm_before_gate:
            y = y * F.silu(z.float())
        return y.to(dtype)
