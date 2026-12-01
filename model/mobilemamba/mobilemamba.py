import os
from functools import partial
import pywt
import torch
from torch import nn
from torch.nn import functional as F
from timm.layers import SqueezeExcite, trunc_normal_
from model.lib_mamba.runtime_config import merge_mobilemamba_ssm_kwargs
from model.lib_mamba.mamba2_ss2d import Mamba2SS2D

def create_wavelet_filter(wave, in_size, out_size, type=torch.float):
    w = pywt.Wavelet(wave)
    dec_hi = torch.tensor(w.dec_hi[::-1], dtype=type)
    dec_lo = torch.tensor(w.dec_lo[::-1], dtype=type)
    dec_filters = torch.stack([dec_lo.unsqueeze(0) * dec_lo.unsqueeze(1),
                               dec_lo.unsqueeze(0) * dec_hi.unsqueeze(1),
                               dec_hi.unsqueeze(0) * dec_lo.unsqueeze(1),
                               dec_hi.unsqueeze(0) * dec_hi.unsqueeze(1)], dim=0)

    dec_filters = dec_filters[:, None].repeat(in_size, 1, 1, 1)

    rec_hi = torch.tensor(w.rec_hi[::-1], dtype=type).flip(dims=[0])
    rec_lo = torch.tensor(w.rec_lo[::-1], dtype=type).flip(dims=[0])
    rec_filters = torch.stack([rec_lo.unsqueeze(0) * rec_lo.unsqueeze(1),
                               rec_lo.unsqueeze(0) * rec_hi.unsqueeze(1),
                               rec_hi.unsqueeze(0) * rec_lo.unsqueeze(1),
                               rec_hi.unsqueeze(0) * rec_hi.unsqueeze(1)], dim=0)

    rec_filters = rec_filters[:, None].repeat(out_size, 1, 1, 1)

    return dec_filters, rec_filters


def wavelet_transform(x, filters):
    b, c, h, w = x.shape
    pad = (filters.shape[2] // 2 - 1, filters.shape[3] // 2 - 1)
    x = F.conv2d(x, filters, stride=2, groups=c, padding=pad)
    x = x.reshape(b, c, 4, h // 2, w // 2)
    return x


def inverse_wavelet_transform(x, filters):
    b, c, _, h_half, w_half = x.shape
    pad = (filters.shape[2] // 2 - 1, filters.shape[3] // 2 - 1)
    x = x.reshape(b, c * 4, h_half, w_half)
    x = F.conv_transpose2d(x, filters, stride=2, groups=c, padding=pad)
    return x


class _ScaleModule(nn.Module):
    def __init__(self, dims, init_scale=1.0, init_bias=0):
        super(_ScaleModule, self).__init__()
        self.dims = dims
        self.weight = nn.Parameter(torch.ones(*dims) * init_scale)
        self.bias = None

    def forward(self, x):
        return torch.mul(self.weight, x)


class MBWTConv2d(nn.Module):
    """Wavelet conv + SSM mixer for MobileMamba.

    Wavelet kernel impl is selected by env var ``MOBILEMAMBA_WAVELET_IMPL``:
      - ``"orig"`` (default): F.conv2d / F.conv_transpose2d (the original code).
      - ``"fast"``: fast_wtconv's Haar CUDA kernel (BGU-CS-VIL/WTConv).
        Numerically equivalent for ``wt_type='db1'`` (db1 IS Haar).
        Weights (``wavelet_convs[i]`` / ``wavelet_scale[i]``) are reused
        unchanged — no retraining needed.
    """

    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1, bias=True, wt_levels=1, wt_type='db1',ssm_ratio=1,forward_type="v05", stage_idx=0):
        super(MBWTConv2d, self).__init__()

        assert in_channels == out_channels

        self.in_channels = in_channels
        self.wt_levels = wt_levels
        self.stride = stride
        self.dilation = 1

        self.wt_filter, self.iwt_filter = create_wavelet_filter(wt_type, in_channels, in_channels, torch.float)
        self.wt_filter = nn.Parameter(self.wt_filter, requires_grad=False)
        self.iwt_filter = nn.Parameter(self.iwt_filter, requires_grad=False)

        self.wt_function = partial(wavelet_transform, filters=self.wt_filter)
        self.iwt_function = partial(inverse_wavelet_transform, filters=self.iwt_filter)

        # Wavelet kernel impl: read env var lazily; only db1 (= Haar) is
        # accelerated by fast_wtconv. Other wavelets always go through `orig`.
        self._wavelet_impl = os.environ.get("MOBILEMAMBA_WAVELET_IMPL", "orig").strip().lower()
        if self._wavelet_impl not in ("orig", "fast"):
            raise ValueError(
                f"MOBILEMAMBA_WAVELET_IMPL must be 'orig' or 'fast', got {self._wavelet_impl!r}"
            )
        if self._wavelet_impl == "fast" and wt_type != "db1":
            # fast_wtconv only supports Haar; fall back silently for non-db1
            self._wavelet_impl = "orig"
        self._haar_module = None    # JIT-compiled lazily on first forward

        _ssm_kwargs = merge_mobilemamba_ssm_kwargs(
            dict(
                d_model=in_channels,
                d_state=1,
                ssm_ratio=ssm_ratio,
                initialize="v2",
                forward_type=forward_type,
                channel_first=True,
                k_group=2,
            )
        )
        # per-stage d_state：全局 d_state 若是 list/tuple（如 [80,96,96]），按 stage_idx 取本 stage 的值。
        _ds = _ssm_kwargs.get("d_state", 1)
        if isinstance(_ds, (list, tuple)):
            _ssm_kwargs["d_state"] = int(_ds[stage_idx] if stage_idx < len(_ds) else _ds[-1])
        # per-stage chunk_size：同理，list（如 [98,49,16]）按 stage_idx 取。
        _ck = _ssm_kwargs.get("chunk_size", None)
        if isinstance(_ck, (list, tuple)):
            _ssm_kwargs["chunk_size"] = int(_ck[stage_idx] if stage_idx < len(_ck) else _ck[-1])
        self.global_atten = Mamba2SS2D(**_ssm_kwargs)
        self.base_scale = _ScaleModule([1, in_channels, 1, 1])

        self.wavelet_convs = nn.ModuleList(
            [nn.Conv2d(in_channels * 4, in_channels * 4, kernel_size, padding='same', stride=1, dilation=1,
                       groups=in_channels * 4, bias=False) for _ in range(self.wt_levels)]
        )

        self.wavelet_scale = nn.ModuleList(
            [_ScaleModule([1, in_channels * 4, 1, 1], init_scale=0.1) for _ in range(self.wt_levels)]
        )

        if self.stride > 1:
            self.stride_filter = nn.Parameter(torch.ones(in_channels, 1, 1, 1), requires_grad=False)
            self.do_stride = lambda x_in: F.conv2d(x_in, self.stride_filter, bias=None, stride=self.stride,
                                                   groups=in_channels)
        else:
            self.do_stride = None

    def _get_haar_module(self):
        """Import WTConv's optional Haar CUDA kernels on first use."""
        if self._haar_module is None:
            import sys
            wtconv_path = os.environ.get("MOBILEMAMBA_WTCONV_PATH")
            if wtconv_path and wtconv_path not in sys.path:
                sys.path.insert(0, wtconv_path)
            from fast_wtconv.cuda_haar import haar_cuda
            self._haar_module = haar_cuda
        return self._haar_module

    def _wavelet_branch_fast(self, x):
        """Haar wavelet branch using fast_wtconv CUDA kernels.

        Reuses self.wavelet_convs[i].weight and self.wavelet_scale[i].weight.
        Supported: wt_levels in {1, 2, 3, 4, 5}; falls back to orig otherwise.
        """
        haar = self._get_haar_module()
        ks = self.wavelet_convs[0].kernel_size[0] if self.wavelet_convs else 5
        padding = ks // 2
        B, C, H, W = x.shape
        if (H & 1) or (W & 1):
            x = F.pad(x, (0, W & 1, 0, H & 1))

        def apply_conv(coeffs_5d, level):
            # coeffs_5d: (B, C, 4, h, w)
            B_, C_, _, h, w = coeffs_5d.shape
            flat = coeffs_5d.reshape(B_, C_ * 4, h, w)
            # NOTE: fast_wtconv's `scaled_depthwise_conv` (a custom autograd
            # Function) breaks under bf16 autocast: it saves `fused_weight` in
            # fp32 (the params' dtype) but autocast makes `grad_output` bf16 in
            # backward → dtype mismatch crash on `conv2d_input`. Workaround: do
            # the same math with plain `F.conv2d` (autocast handles dtype),
            # losing the +17% kernel speedup but gaining correctness. The
            # forward call still benefits from `fast_wtconv`'s `haar2d` /
            # `ihaar2d` CUDA kernels (those don't have this bug).
            conv = self.wavelet_convs[level]
            scale = self.wavelet_scale[level].weight       # (1, 4C, 1, 1)
            fused_weight = (scale.view(-1, 1, 1, 1) * conv.weight)
            out = F.conv2d(flat, fused_weight, bias=None, padding=padding,
                           groups=conv.groups)
            return out.view(B_, C_, 4, h, w)

        if self.wt_levels == 1:
            l1 = haar.haar2d(x)
            l1c = apply_conv(l1, 0)
            return haar.ihaar2d(l1c, output_size=(H, W))[:, :, :H, :W]
        if self.wt_levels == 2:
            l1, l2 = haar.haar2d_double(x)
            l1c = apply_conv(l1, 0); l2c = apply_conv(l2, 1)
            return haar.ihaar2d_double(l1c, l2c, (H, W))[:, :, :H, :W]
        if self.wt_levels == 3:
            l1, l2, l3 = haar.haar2d_triple(x)
            l1c = apply_conv(l1, 0); l2c = apply_conv(l2, 1); l3c = apply_conv(l3, 2)
            return haar.ihaar2d_triple(l1c, l2c, l3c, (H, W))[:, :, :H, :W]
        if self.wt_levels == 4:
            l1, l2, l3, l4 = haar.haar2d_quad(x)
            l1c = apply_conv(l1, 0); l2c = apply_conv(l2, 1)
            l3c = apply_conv(l3, 2); l4c = apply_conv(l4, 3)
            return haar.ihaar2d_quad(l1c, l2c, l3c, l4c, (H, W))[:, :, :H, :W]
        if self.wt_levels == 5:
            l1, l2, l3, l4, l5 = haar.haar2d_quint(x)
            l1c = apply_conv(l1, 0); l2c = apply_conv(l2, 1)
            l3c = apply_conv(l3, 2); l4c = apply_conv(l4, 3); l5c = apply_conv(l5, 4)
            return haar.ihaar2d_quint(l1c, l2c, l3c, l4c, l5c, (H, W))[:, :, :H, :W]
        # Unsupported wt_levels: fall through to orig path
        return None

    def forward(self, x):
        if self._wavelet_impl == "fast":
            x_tag = self._wavelet_branch_fast(x)
            if x_tag is not None:
                y = self.base_scale(self.global_atten(x))
                y = y + x_tag
                if self.do_stride is not None:
                    y = self.do_stride(y)
                return y
            # else: fast path doesn't support these wt_levels; fall through

        x_ll_in_levels = []
        x_h_in_levels = []
        shapes_in_levels = []

        curr_x_ll = x

        for i in range(self.wt_levels):
            curr_shape = curr_x_ll.shape
            shapes_in_levels.append(curr_shape)
            if (curr_shape[2] % 2 > 0) or (curr_shape[3] % 2 > 0):
                curr_pads = (0, curr_shape[3] % 2, 0, curr_shape[2] % 2)
                curr_x_ll = F.pad(curr_x_ll, curr_pads)

            curr_x = self.wt_function(curr_x_ll)
            curr_x_ll = curr_x[:, :, 0, :, :]

            shape_x = curr_x.shape
            curr_x_tag = curr_x.reshape(shape_x[0], shape_x[1] * 4, shape_x[3], shape_x[4])
            curr_x_tag = self.wavelet_scale[i](self.wavelet_convs[i](curr_x_tag))
            curr_x_tag = curr_x_tag.reshape(shape_x)

            x_ll_in_levels.append(curr_x_tag[:, :, 0, :, :])
            x_h_in_levels.append(curr_x_tag[:, :, 1:4, :, :])

        next_x_ll = 0

        for i in range(self.wt_levels - 1, -1, -1):
            curr_x_ll = x_ll_in_levels.pop()
            curr_x_h = x_h_in_levels.pop()
            curr_shape = shapes_in_levels.pop()

            curr_x_ll = curr_x_ll + next_x_ll

            curr_x = torch.cat([curr_x_ll.unsqueeze(2), curr_x_h], dim=2)
            next_x_ll = self.iwt_function(curr_x)

            next_x_ll = next_x_ll[:, :, :curr_shape[2], :curr_shape[3]]

        x_tag = next_x_ll
        assert len(x_ll_in_levels) == 0

        x = self.base_scale(self.global_atten(x))
        x = x + x_tag

        if self.do_stride is not None:
            x = self.do_stride(x)

        return x


class Conv2d_BN(torch.nn.Sequential):
    def __init__(self, a, b, ks=1, stride=1, pad=0, dilation=1,
                 groups=1, bn_weight_init=1,):
        super().__init__()
        self.add_module('c', torch.nn.Conv2d(
            a, b, ks, stride, pad, dilation, groups, bias=False))
        self.add_module('bn', torch.nn.BatchNorm2d(b))
        torch.nn.init.constant_(self.bn.weight, bn_weight_init)
        torch.nn.init.constant_(self.bn.bias, 0)

    @torch.no_grad()
    def fuse(self):
        c, bn = self._modules.values()
        w = bn.weight / (bn.running_var + bn.eps) ** 0.5
        w = c.weight * w[:, None, None, None]
        b = bn.bias - bn.running_mean * bn.weight / \
            (bn.running_var + bn.eps) ** 0.5
        m = torch.nn.Conv2d(w.size(1) * self.c.groups, w.size(
            0), w.shape[2:], stride=self.c.stride, padding=self.c.padding, dilation=self.c.dilation,
                            groups=self.c.groups)
        m.weight.data.copy_(w)
        m.bias.data.copy_(b)
        return m


class BN_Linear(torch.nn.Sequential):
    def __init__(self, a, b, bias=True, std=0.02):
        super().__init__()
        self.add_module('bn', torch.nn.BatchNorm1d(a))
        self.add_module('l', torch.nn.Linear(a, b, bias=bias))
        trunc_normal_(self.l.weight, std=std)
        if bias:
            torch.nn.init.constant_(self.l.bias, 0)

    def forward(self, x):
        x = self.bn(x)
        # sm_80 (A800/A100) bf16 cublasGemmEx requires n%16==0,
        # but num_classes=1000 violates this. Use fp32 on sm_80 only.
        # autocast must be disabled, else the fp32 cast is silently undone.
        if x.dtype != torch.float32 and torch.cuda.is_available() and \
                torch.cuda.get_device_capability(x.device)[0] < 9:
            with torch.autocast(device_type='cuda', enabled=False):
                out = torch.nn.functional.linear(
                    x.float(),
                    self.l.weight.float(),
                    self.l.bias.float() if self.l.bias is not None else None,
                )
            return out.to(x.dtype)
        return self.l(x)

    @torch.no_grad()
    def fuse(self):
        bn, l = self._modules.values()
        w = bn.weight / (bn.running_var + bn.eps) ** 0.5
        b = bn.bias - self.bn.running_mean * \
            self.bn.weight / (bn.running_var + bn.eps) ** 0.5
        w = l.weight * w[None, :]
        if l.bias is None:
            b = b @ self.l.weight.T
        else:
            b = (l.weight @ b[:, None]).view(-1) + self.l.bias
        m = torch.nn.Linear(w.size(1), w.size(0))
        m.weight.data.copy_(w)
        m.bias.data.copy_(b)
        return m


class PatchMerging(torch.nn.Module):
    def __init__(self, dim, out_dim):
        super().__init__()
        hid_dim = int(dim * 4)
        self.conv1 = Conv2d_BN(dim, hid_dim, 1, 1, 0, )
        self.act = torch.nn.ReLU()
        self.conv2 = Conv2d_BN(hid_dim, hid_dim, 3, 2, 1, groups=hid_dim,)
        self.se = SqueezeExcite(hid_dim, .25)
        self.conv3 = Conv2d_BN(hid_dim, out_dim, 1, 1, 0,)

    def forward(self, x):
        x = self.conv3(self.se(self.act(self.conv2(self.act(self.conv1(x))))))
        return x


class Residual(torch.nn.Module):
    def __init__(self, m, drop=0.):
        super().__init__()
        self.m = m
        self.drop = drop

    def forward(self, x):
        if self.training and self.drop > 0:
            return x + self.m(x) * torch.rand(x.size(0), 1, 1, 1,
                                              device=x.device).ge_(self.drop).div(1 - self.drop).detach()
        else:
            return x + self.m(x)


class FFN(torch.nn.Module):
    def __init__(self, ed, h):
        super().__init__()
        self.pw1 = Conv2d_BN(ed, h)
        self.act = torch.nn.ReLU()
        self.pw2 = Conv2d_BN(h, ed, bn_weight_init=0)

    def forward(self, x):
        x = self.pw2(self.act(self.pw1(x)))
        return x


def replace_batchnorm(net):
    for child_name, child in net.named_children():
        if hasattr(child, 'fuse'):
            fused = child.fuse()
            setattr(net, child_name, fused)
            replace_batchnorm(fused)
        elif isinstance(child, torch.nn.BatchNorm2d):
            setattr(net, child_name, torch.nn.Identity())
        else:
            replace_batchnorm(child)
