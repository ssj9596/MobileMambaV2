"""Three-stage MobileMambaV2 backbone for the MobileMamba classification trainer."""
import torch
from torch import nn
from torch.nn import functional as F
from timm.layers import DropPath
from model import MODEL
from model.mobilemamba.mobilemamba import (
    BN_Linear, Conv2d_BN, FFN, MBWTConv2d, PatchMerging, Residual, replace_batchnorm,
)

def _resolve_padded_attn_dim(dim, pad_multiple):
    if dim <= 0:
        return 0
    if pad_multiple is None:
        return dim
    pad_multiple = int(pad_multiple)
    if pad_multiple <= 1:
        return dim
    return int(((dim + pad_multiple - 1) // pad_multiple) * pad_multiple)


def _resolve_num_heads(dim, requested_heads=None, target_head_dim=16, max_heads=8):
    if dim <= 0:
        return 1
    if requested_heads is not None and int(requested_heads) > 0:
        num_heads = min(int(requested_heads), dim)
    else:
        num_heads = max(1, min(max_heads, dim // target_head_dim))
        if num_heads == 0:
            num_heads = 1
    while dim % num_heads != 0 and num_heads > 1:
        num_heads -= 1
    return max(1, num_heads)


def _as_window_size(value):
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError(f"A rectangular window needs height and width, got {value!r}.")
        window = tuple(int(v) for v in value)
        if min(window) <= 0:
            raise ValueError(f"Window dimensions must be positive, got {value!r}.")
        return window
    window = int(value)
    if window <= 0:
        raise ValueError(f"Window dimensions must be positive, got {value!r}.")
    return window


def _window_hw(window_size):
    size = _as_window_size(window_size)
    return size if isinstance(size, tuple) else (size, size)


def window_partition(x, window_size):
    b, c, h, w = x.shape
    wh, ww = _window_hw(window_size)
    x = x.view(b, c, h // wh, wh, w // ww, ww)
    return x.permute(0, 2, 4, 3, 5, 1).reshape(-1, wh * ww, c)


def window_reverse(windows, window_size, h, w):
    wh, ww = _window_hw(window_size)
    b = windows.shape[0] // ((h // wh) * (w // ww))
    x = windows.view(b, h // wh, w // ww, wh, ww, -1)
    return x.permute(0, 5, 1, 3, 2, 4).reshape(b, -1, h, w)


class MambaVisionAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=True,
        qk_norm=False,
        attn_drop=0.0,
        proj_drop=0.0,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.fused_attn = True

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        b, n, c = x.shape
        # sm_80 (A800/A100) bf16 cublasGemmEx requires m%16==0, but
        # m=batch*num_windows can be small (e.g. 4). Run attention in fp32
        # with autocast disabled on sm_80 only (sm_90 keeps the fast bf16 path).
        sm80 = (x.is_cuda and torch.cuda.get_device_capability(x.device)[0] < 9)
        if sm80:
            orig_dtype = x.dtype
            with torch.autocast(device_type='cuda', enabled=False):
                x = x.float()
                qkv = F.linear(
                    x, self.qkv.weight.float(),
                    self.qkv.bias.float() if self.qkv.bias is not None else None,
                ).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
                q, k, v = qkv.unbind(0)
                q, k = self.q_norm(q), self.k_norm(k)
                if self.fused_attn:
                    x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p)
                else:
                    q = q * self.scale
                    attn = (q @ k.transpose(-2, -1)).softmax(dim=-1)
                    attn = self.attn_drop(attn)
                    x = attn @ v
                x = x.transpose(1, 2).reshape(b, n, c)
                x = F.linear(
                    x, self.proj.weight.float(),
                    self.proj.bias.float() if self.proj.bias is not None else None,
                )
            x = self.proj_drop(x.to(orig_dtype))
            return x

        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        if self.fused_attn:
            x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p)
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(b, n, c)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class WindowAttention2d(nn.Module):
    def __init__(self, dim, window_size, num_heads=None, qkv_bias=True, qk_norm=False):
        super().__init__()
        self.dim = dim
        self.window_size = _as_window_size(window_size)
        self.norm = nn.LayerNorm(dim)
        self.attn = MambaVisionAttention(
            dim=dim,
            num_heads=_resolve_num_heads(dim, num_heads),
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            norm_layer=nn.LayerNorm,
        )

    def forward(self, x):
        b, c, h, w = x.shape
        ws = self.window_size
        wh, ww = _window_hw(ws)
        pad_r = (ww - w % ww) % ww
        pad_b = (wh - h % wh) % wh
        if pad_r > 0 or pad_b > 0:
            x = F.pad(x, (0, pad_r, 0, pad_b))
        hp, wp = x.shape[-2:]

        windows = window_partition(x, ws)
        windows = self.norm(windows)
        windows = self.attn(windows)
        x = window_reverse(windows, ws, hp, wp)
        if pad_r > 0 or pad_b > 0:
            x = x[:, :, :h, :w].contiguous()
        return x


class LocalBranchMVPad(nn.Module):
    def __init__(
        self,
        dim,
        kernels,
        attn_window_size=None,
        attn_pad_multiple=8,
        attn_heads=None,
    ):
        super().__init__()
        window_size = kernels if attn_window_size is None else _as_window_size(attn_window_size)
        self.input_dim = int(dim)
        self.attn_dim = _resolve_padded_attn_dim(dim, attn_pad_multiple)
        self.pad_channels = self.attn_dim - self.input_dim
        self.op = WindowAttention2d(self.attn_dim, window_size=window_size, num_heads=attn_heads)

    def forward(self, x):
        if self.pad_channels > 0:
            x = torch.cat(
                [x, x.new_zeros(x.shape[0], self.pad_channels, x.shape[2], x.shape[3])],
                dim=1,
            )
        x = self.op(x)
        if self.pad_channels > 0:
            x = x[:, : self.input_dim].contiguous()
        return x


class MRFFI2(nn.Module):
    def __init__(self, dim, global_channels, local_channels, kernels, ssm_ratio,
                 window, pad_multiple, heads, stage_idx):
        super().__init__()
        self.global_channels = global_channels
        self.local_channels = local_channels
        self.identity_channels = dim - global_channels - local_channels
        if min(global_channels, local_channels, self.identity_channels) < 0:
            raise ValueError("The channel allocation must fit the stage width.")
        self.local_op = LocalBranchMVPad(local_channels, kernels, window, pad_multiple, heads) if local_channels else nn.Identity()
        self.global_op = MBWTConv2d(
            global_channels, global_channels, kernels, wt_levels=1,
            ssm_ratio=ssm_ratio, forward_type="v052d", stage_idx=stage_idx,
        ) if global_channels else nn.Identity()
        self.proj = nn.Sequential(nn.ReLU(), Conv2d_BN(dim, dim, bn_weight_init=0))

    def forward(self, x):
        x1, x2, x3 = torch.split(
            x,
            [self.global_channels, self.local_channels, self.identity_channels],
            dim=1,
        )
        x1 = self.global_op(x1)
        x2 = self.local_op(x2)
        x = self.proj(torch.cat([x1, x2, x3], dim=1))
        return x

class FeatureInteraction(nn.Module):
    def __init__(self, *args):
        super().__init__()
        self.attn = MRFFI2(*args)

    def forward(self, x):
        return self.attn(x)


class Block(nn.Module):
    def __init__(self, width, global_channels, local_channels, kernel, ssm_ratio,
                 window, pad_multiple, heads, stage, rate, mode):
        super().__init__()
        self.dw0 = Residual(Conv2d_BN(width, width, 3, 1, 1, groups=width, bn_weight_init=0.0))
        self.ffn0 = Residual(FFN(width, 2 * width))
        self.mixer = Residual(FeatureInteraction(width, global_channels, local_channels,
                                                kernel, ssm_ratio, window, pad_multiple, heads, stage))
        self.dw1 = Residual(Conv2d_BN(width, width, 3, 1, 1, groups=width, bn_weight_init=0.0))
        self.ffn1 = Residual(FFN(width, 2 * width))
        self.drop_path_mode = mode
        self.drop_path = DropPath(rate) if rate else nn.Identity()

    def forward(self, x):
        shortcut = x
        if self.drop_path_mode == "all":
            x = self.ffn1(self.dw1(self.mixer(self.ffn0(self.dw0(x)))))
            return shortcut + self.drop_path(x)

        # VMamba-like split stochastic depth: independently sample the two
        # main residual branches (token mixer and post-mixer FFN). The outer
        # block skip remains deterministic, so split/all are exactly
        # equivalent when drop_path=0 or during evaluation.
        x = self.ffn0(self.dw0(x))
        x = x + self.drop_path(self.mixer.m(x))
        x = self.dw1(x)
        x = x + self.drop_path(self.ffn1.m(x))
        return shortcut + x

class MobileMambaV2Backbone(nn.Module):
    def __init__(self, *, embed_dim, depth, global_channels, local_channels,
                 local_attn_window, local_attn_pad_multiple, local_attn_heads,
                 img_size=224, num_classes=1000, in_chans=3, ssm_ratio=2,
                 drop_path=0., drop_path_mode="all", distillation=False):
        super().__init__()
        schedules = (embed_dim, depth, global_channels, local_channels,
                     local_attn_window, local_attn_pad_multiple, local_attn_heads)
        if any(len(values) != 3 for values in schedules):
            raise ValueError("Each stage setting must have three entries.")
        if drop_path_mode not in ("split", "all"):
            raise ValueError("Expected split or all for drop_path_mode.")
        self.patch_embed = nn.Sequential(
            Conv2d_BN(in_chans, embed_dim[0] // 8, 3, 2, 1),
            nn.ReLU(),
            Conv2d_BN(embed_dim[0] // 8, embed_dim[0] // 4, 3, 2, 1),
            nn.ReLU(),
            Conv2d_BN(embed_dim[0] // 4, embed_dim[0] // 2, 3, 2, 1),
            nn.ReLU(),
            Conv2d_BN(embed_dim[0] // 2, embed_dim[0], 3, 2, 1),
        )

        stages = [[], [], []]
        widths = embed_dim
        rates = iter(torch.linspace(0, drop_path, sum(depth)).tolist())
        for i, (width, blocks) in enumerate(zip(widths, depth)):
            if i:
                previous = widths[i - 1]
                stages[i].extend((
                    nn.Sequential(Residual(Conv2d_BN(previous, previous, 3, 1, 1, groups=previous)),
                                  Residual(FFN(previous, previous * 2))),
                    PatchMerging(previous, width),
                    nn.Sequential(Residual(Conv2d_BN(width, width, 3, 1, 1, groups=width)),
                                  Residual(FFN(width, width * 2))),
                ))
            for _ in range(blocks):
                stages[i].append(Block(
                    width, global_channels[i], local_channels[i], (7, 5, 3)[i], ssm_ratio,
                    local_attn_window[i], local_attn_pad_multiple[i], local_attn_heads[i],
                    i, next(rates), drop_path_mode,
                ))
        self.blocks1, self.blocks2, self.blocks3 = (nn.Sequential(*stage) for stage in stages)
        self.head = BN_Linear(embed_dim[-1], num_classes) if num_classes > 0 else nn.Identity()
        self.distillation = distillation
        if distillation:
            self.head_dist = BN_Linear(embed_dim[-1], num_classes) if num_classes > 0 else nn.Identity()

    @torch.jit.ignore
    def no_weight_decay(self):
        return {x for x in self.state_dict().keys() if "attention_biases" in x}

    def forward_features(self, x):
        """Return the final spatial feature map before global pooling."""
        x = self.patch_embed(x)
        x = self.blocks1(x)
        x = self.blocks2(x)
        return self.blocks3(x)

    def forward(self, x):
        x = F.adaptive_avg_pool2d(self.forward_features(x), 1).flatten(1)
        if self.distillation:
            x = self.head(x), self.head_dist(x)
            if not self.training:
                x = (x[0] + x[1]) / 2
        else:
            x = self.head(x)
        return x


@MODEL.register_module
def MobileMambaV2(pretrained=False, pretrained_cfg=None, fuse=False, **kwargs):
    model = MobileMambaV2Backbone(**kwargs)
    if fuse:
        replace_batchnorm(model)
    return model
