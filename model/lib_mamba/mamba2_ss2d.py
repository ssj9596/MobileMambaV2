import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .torch_ssd import RMSNormGated, mamba_chunk_scan_combined
from .vmambanew import Conv2d_BN


_MAMBA2_SS2D_RUNTIME_LOGGED = False


def _bidi_use_flip() -> bool:
    """Env-var switch.

    ``MOBILEMAMBA_BIDI_USE_FLIP=1`` makes the k=2 bidirectional scan/merge use
    plain ``torch.flip``+``torch.stack``+add instead of the Triton kernels
    (``cross_scan_fn_k2``/``cross_merge_fn_k2``). Mathematically identical for
    k=2 — the Triton kernel reorders memory once, while flip emits a contiguous
    copy. The default (Triton) tends to win at large batch/long seq; flip can
    win when L is small enough that Triton's launch overhead dominates.
    """
    return os.environ.get("MOBILEMAMBA_BIDI_USE_FLIP", "0").strip().lower() in ("1", "true", "yes", "on")


def _log_mamba2_ss2d_runtime_once(message: str):
    global _MAMBA2_SS2D_RUNTIME_LOGGED
    if _MAMBA2_SS2D_RUNTIME_LOGGED:
        return
    print(message, flush=True)
    _MAMBA2_SS2D_RUNTIME_LOGGED = True


def _pick_headdim(d_inner: int, max_headdim: int = 64) -> int:
    for candidate in (128, 64, 32, 16, 8, 4, 2, 1):
        if candidate <= max_headdim and d_inner % candidate == 0:
            return candidate
    return 1


class Mamba2SS2D(nn.Module):
    def __init__(
        self,
        d_model=96,
        d_state=64,
        ssm_ratio=2.0,
        channel_first=False,
        k_group=2,
        d_conv=4,
        conv_bias=True,
        headdim=None,
        ngroups=1,
        chunk_size=256,
        rmsnorm=True,
        norm_before_gate=False,
        stem_mode="conv2d_bn",
        dt_min=0.001,
        dt_max=0.1,
        dt_init_floor=1e-4,
        A_init_range=(1, 16),
        **kwargs,
    ):
        super().__init__()
        for ignored_key in (
            "forward_type",
            "initialize",
            "dropout",
            "bias",
            "use_mem_eff_path",
        ):
            kwargs.pop(ignored_key, None)
        if kwargs:
            unsupported = ", ".join(sorted(kwargs))
            raise TypeError(f"Unsupported kwargs for Mamba2SS2D: {unsupported}")
        if k_group != 2:
            raise ValueError(f"Mamba2SS2D currently only supports k_group=2, got {k_group}.")

        expand = max(1, int(math.ceil(ssm_ratio)))
        self.channel_first = channel_first
        self.k_group = k_group
        self.d_model = d_model
        self.d_state = max(1, int(d_state))
        self.ngroups = max(1, int(ngroups))
        self.chunk_size = int(chunk_size)
        self.rmsnorm = bool(rmsnorm)
        self.norm_before_gate = bool(norm_before_gate)

        self.d_inner = expand * self.d_model
        if headdim is None:
            headdim = _pick_headdim(self.d_inner)
        if self.d_inner % headdim != 0:
            raise ValueError(
                f"Mamba2SS2D requires d_inner={self.d_inner} divisible by headdim={headdim}."
            )
        if self.d_inner % self.ngroups != 0:
            raise ValueError(
                f"Mamba2SS2D requires d_inner={self.d_inner} divisible by ngroups={self.ngroups}."
            )
        self.headdim = int(headdim)
        self.nheads = self.d_inner // self.headdim

        self.pre_scan_dim = self.d_inner + 2 * self.ngroups * self.d_state
        self.scan_param_dim = 2 * self.ngroups * self.d_state + self.nheads

        # stem_mode: "conv2d_bn" (default, original behavior), "linear" (no BN
        # via plain Linear + reshape), or "conv1x1" (no BN via 1×1 Conv2d).
        # All produce the same algebraic mapping (C → d_inner+pre_scan_dim) but:
        #   conv2d_bn: Conv2d(1×1) + BN → BN-folded at inference (same as default)
        #   linear:    nn.Linear on (B,L,C); needs flatten/transpose around it
        #   conv1x1:   nn.Conv2d(1×1) with bias; stays in (B,C,H,W), no reshape
        # `conv1x1` is the same algebra as `linear` but skips the 2 reshapes,
        # closing the perf gap to FLA Mamba2-Bidi's linear stem.
        if stem_mode not in ("conv2d_bn", "linear", "conv1x1"):
            raise ValueError(
                f"stem_mode must be 'conv2d_bn'|'linear'|'conv1x1', got {stem_mode!r}."
            )
        self.stem_mode = stem_mode
        if stem_mode == "linear":
            self.in_proj = nn.Linear(self.d_model, self.d_inner + self.pre_scan_dim, bias=True)
        elif stem_mode == "conv1x1":
            self.in_proj = nn.Conv2d(self.d_model, self.d_inner + self.pre_scan_dim,
                                     kernel_size=1, bias=True)
        else:
            self.in_proj = Conv2d_BN(self.d_model, self.d_inner + self.pre_scan_dim)
        self.with_dconv = d_conv > 1
        if self.with_dconv:
            self.conv2d = nn.Conv2d(
                in_channels=self.pre_scan_dim,
                out_channels=self.pre_scan_dim,
                kernel_size=d_conv,
                padding="same",
                groups=self.pre_scan_dim,
                bias=conv_bias,
            )
        else:
            self.conv2d = nn.Identity()
        self.act = nn.SiLU()

        scan_proj = [
            nn.Linear(self.pre_scan_dim, self.scan_param_dim, bias=False)
            for _ in range(self.k_group)
        ]
        self.scan_proj_weight = nn.Parameter(
            torch.stack([layer.weight for layer in scan_proj], dim=0)
        )
        del scan_proj

        dt = torch.exp(
            torch.rand(self.nheads, dtype=torch.float32)
            * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt.unsqueeze(0).repeat(self.k_group, 1))
        self.dt_bias._no_weight_decay = True

        if not (A_init_range[0] > 0 and A_init_range[1] >= A_init_range[0]):
            raise ValueError(f"Invalid A_init_range={A_init_range}.")
        A = torch.empty(self.nheads, dtype=torch.float32).uniform_(*A_init_range)
        self.A_log = nn.Parameter(torch.log(A).unsqueeze(0).repeat(self.k_group, 1))
        self.A_log._no_weight_decay = True

        self.D = nn.Parameter(torch.ones(self.k_group, self.nheads))
        self.D._no_weight_decay = True

        if self.rmsnorm:
            self.norm = RMSNormGated(
                self.d_inner,
                eps=1e-5,
                group_size=self.d_inner // self.ngroups,
                norm_before_gate=self.norm_before_gate,
            )

        if stem_mode == "linear":
            self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=True)
        elif stem_mode == "conv1x1":
            self.out_proj = nn.Conv2d(self.d_inner, self.d_model, kernel_size=1, bias=True)
        else:
            self.out_proj = Conv2d_BN(self.d_inner, self.d_model)

        _log_mamba2_ss2d_runtime_once(
            f"[mobilemamba] mamba2_ss2d: strict SS2D-style Mamba2 "
            f"(shared stem + direction-specific scan params), "
            f"d_inner={self.d_inner}, headdim={self.headdim}, nheads={self.nheads}, "
            f"d_state={self.d_state}, d_conv={d_conv}, chunk_size={self.chunk_size}, "
            f"ngroups={self.ngroups}, rmsnorm={self.rmsnorm}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_was_channel_first = self.channel_first
        if not input_was_channel_first:
            x = x.permute(0, 3, 1, 2).contiguous()

        batch_size, _, height, width = x.shape
        seqlen = height * width
        branches = self.k_group

        # in_proj: Linear acts on (B, L, C); Conv2d_BN / Conv2d(1×1) on (B, C, H, W).
        if self.stem_mode == "linear":
            x_lc = x.flatten(2).transpose(1, 2)                        # (B, L, C)
            proj = self.in_proj(x_lc).transpose(1, 2).reshape(
                batch_size, self.d_inner + self.pre_scan_dim, height, width
            )
        else:  # "conv2d_bn" or "conv1x1"
            proj = self.in_proj(x)
        z, scan_feat = proj.split([self.d_inner, self.pre_scan_dim], dim=1)

        scan_feat = self.conv2d(scan_feat)
        scan_feat = self.act(scan_feat)

        bidi_force_torch = not x.is_cuda or _bidi_use_flip()
        if bidi_force_torch:
            # Inline flip+stack — skips `cross_scan_fn_k2`'s `torch.autograd.Function`
            # wrapper plus the Python-side branch checks in `cross_scan_fwd`. For
            # k=2 this is mathematically identical, just ~3% faster at our short L.
            flat = scan_feat.flatten(2)                                   # (B, C, L)
            scanned = torch.stack([flat, flat.flip(dims=[-1])], dim=1).contiguous()
        else:
            from .csm_tritonk2 import cross_scan_fn_k2
            scanned = cross_scan_fn_k2(
                scan_feat,
                in_channel_first=True,
                out_channel_first=True,
                scans=2,
                force_torch=False,
            ).contiguous()
        scan_params = F.conv1d(
            scanned.view(batch_size, branches * self.pre_scan_dim, seqlen),
            self.scan_proj_weight.view(branches * self.scan_param_dim, self.pre_scan_dim, 1),
            groups=branches,
        )
        scan_params = scan_params.view(batch_size, branches, self.scan_param_dim, seqlen)

        x_raw = scanned[:, :, :self.d_inner, :]
        B_raw, C_raw, dt_raw = torch.split(
            scan_params,
            [self.ngroups * self.d_state, self.ngroups * self.d_state, self.nheads],
            dim=2,
        )

        A = -torch.exp(self.A_log.float())  # (K, nheads)

        # Fold the K branches into the head dimension so a single
        # mamba_chunk_scan_combined call processes both directions in parallel.
        # K branches are concatenated along nheads (and ngroups for B/C); since
        # mamba2 heads are independent, this is mathematically equivalent to the
        # per-branch loop but avoids the Python-level kernel launch serialization.
        x_par = rearrange(x_raw, "b k d l -> b l (k d)")  # (B, L, K*d_inner)
        x_par = rearrange(x_par, "b l (kh p) -> b l kh p", p=self.headdim)  # (B, L, K*nheads, headdim)
        dt_par = rearrange(dt_raw, "b k h l -> b l (k h)")  # (B, L, K*nheads)
        B_par = rearrange(B_raw, "b k (g n) l -> b l (k g) n", g=self.ngroups)  # (B, L, K*ngroups, dstate)
        C_par = rearrange(C_raw, "b k (g n) l -> b l (k g) n", g=self.ngroups)  # (B, L, K*ngroups, dstate)
        A_par = rearrange(A, "k h -> (k h)")  # (K*nheads,)
        D_par = rearrange(self.D, "k h -> (k h)")  # (K*nheads,)
        dt_bias_par = rearrange(self.dt_bias, "k h -> (k h)")  # (K*nheads,)

        y_par = mamba_chunk_scan_combined(
            x_par,
            dt_par,
            A_par,
            B_par,
            C_par,
            chunk_size=self.chunk_size,
            D=D_par,
            z=None,
            dt_bias=dt_bias_par,
            dt_softplus=True,
        )  # (B, L, K*nheads, headdim)

        y = rearrange(y_par, "b l (k h) p -> b k (h p) l", k=branches).contiguous()
        if bidi_force_torch:
            # Inline merge: branches[0] + branches[1] flipped along seq dim.
            # Mathematically identical to cross_merge_fn_k2(force_torch=True),
            # without the autograd.Function wrapper overhead.
            y = (y[:, 0] + y[:, 1].flip(dims=[-1]))                       # (B, d_inner, L)
            y = y.view(batch_size, self.d_inner, height, width)
        else:
            from .csm_tritonk2 import cross_merge_fn_k2
            y = y.view(batch_size, branches, self.d_inner, height, width)
            y = cross_merge_fn_k2(
                y,
                in_channel_first=True,
                out_channel_first=True,
                scans=2,
                force_torch=False,
            )
            y = y.view(batch_size, self.d_inner, height, width)

        if self.rmsnorm:
            y_flat = y.flatten(2).transpose(1, 2).contiguous()
            z_flat = z.flatten(2).transpose(1, 2).contiguous()
            y = self.norm(y_flat, z_flat)
            y = y.transpose(1, 2).reshape(batch_size, self.d_inner, height, width).contiguous()
        else:
            y = y * self.act(z)

        if self.stem_mode == "linear":
            y_lc = y.to(dtype=z.dtype).flatten(2).transpose(1, 2)       # (B, L, d_inner)
            out = self.out_proj(y_lc).transpose(1, 2).reshape(
                batch_size, self.d_model, height, width
            )
        else:  # "conv2d_bn" or "conv1x1"
            out = self.out_proj(y.to(dtype=z.dtype))
        if not input_was_channel_first:
            out = out.permute(0, 2, 3, 1).contiguous()
        return out


    def _forward_loop(self, x: torch.Tensor) -> torch.Tensor:
        """Reference implementation that calls mamba_chunk_scan_combined once
        per K branch in a Python for-loop. Kept for numerical-equivalence tests
        against the parallel forward(); not used at runtime."""
        input_was_channel_first = self.channel_first
        if not input_was_channel_first:
            x = x.permute(0, 3, 1, 2).contiguous()

        batch_size, _, height, width = x.shape
        seqlen = height * width
        branches = self.k_group

        # in_proj: Linear acts on (B, L, C); Conv2d_BN / Conv2d(1×1) on (B, C, H, W).
        if self.stem_mode == "linear":
            x_lc = x.flatten(2).transpose(1, 2)                        # (B, L, C)
            proj = self.in_proj(x_lc).transpose(1, 2).reshape(
                batch_size, self.d_inner + self.pre_scan_dim, height, width
            )
        else:  # "conv2d_bn" or "conv1x1"
            proj = self.in_proj(x)
        z, scan_feat = proj.split([self.d_inner, self.pre_scan_dim], dim=1)

        scan_feat = self.conv2d(scan_feat)
        scan_feat = self.act(scan_feat)

        bidi_force_torch = not x.is_cuda or _bidi_use_flip()
        if bidi_force_torch:
            # Inline flip+stack — skips `cross_scan_fn_k2`'s `torch.autograd.Function`
            # wrapper plus the Python-side branch checks in `cross_scan_fwd`. For
            # k=2 this is mathematically identical, just ~3% faster at our short L.
            flat = scan_feat.flatten(2)                                   # (B, C, L)
            scanned = torch.stack([flat, flat.flip(dims=[-1])], dim=1).contiguous()
        else:
            from .csm_tritonk2 import cross_scan_fn_k2
            scanned = cross_scan_fn_k2(
                scan_feat,
                in_channel_first=True,
                out_channel_first=True,
                scans=2,
                force_torch=False,
            ).contiguous()
        scan_params = F.conv1d(
            scanned.view(batch_size, branches * self.pre_scan_dim, seqlen),
            self.scan_proj_weight.view(branches * self.scan_param_dim, self.pre_scan_dim, 1),
            groups=branches,
        )
        scan_params = scan_params.view(batch_size, branches, self.scan_param_dim, seqlen)

        x_raw = scanned[:, :, :self.d_inner, :]
        B_raw, C_raw, dt_raw = torch.split(
            scan_params,
            [self.ngroups * self.d_state, self.ngroups * self.d_state, self.nheads],
            dim=2,
        )

        branch_outputs = []
        A = -torch.exp(self.A_log.float())
        for branch_idx in range(branches):
            x_branch = x_raw[:, branch_idx].permute(0, 2, 1).contiguous()
            B_branch = B_raw[:, branch_idx].permute(0, 2, 1).contiguous()
            C_branch = C_raw[:, branch_idx].permute(0, 2, 1).contiguous()
            dt_branch = dt_raw[:, branch_idx].permute(0, 2, 1).contiguous()

            y_branch = mamba_chunk_scan_combined(
                rearrange(x_branch, "b l (h p) -> b l h p", p=self.headdim),
                dt_branch,
                A[branch_idx],
                rearrange(B_branch, "b l (g n) -> b l g n", g=self.ngroups).contiguous(),
                rearrange(C_branch, "b l (g n) -> b l g n", g=self.ngroups).contiguous(),
                chunk_size=self.chunk_size,
                D=self.D[branch_idx],
                z=None,
                dt_bias=self.dt_bias[branch_idx],
                dt_softplus=True,
            )
            branch_outputs.append(y_branch)

        y = torch.stack(branch_outputs, dim=1)
        y = rearrange(y, "b k l h p -> b k (h p) l").contiguous()
        y = y.view(batch_size, branches, self.d_inner, height, width).contiguous()
        if bidi_force_torch:
            flat = y.flatten(3)
            y = flat[:, 0] + flat[:, 1].flip(-1)
        else:
            from .csm_tritonk2 import cross_merge_fn_k2
            y = cross_merge_fn_k2(
                y, in_channel_first=True, out_channel_first=True,
                scans=2, force_torch=False,
            )
        y = y.view(batch_size, self.d_inner, height, width).contiguous()

        if self.rmsnorm:
            y_flat = y.flatten(2).transpose(1, 2).contiguous()
            z_flat = z.flatten(2).transpose(1, 2).contiguous()
            y = self.norm(y_flat, z_flat)
            y = y.transpose(1, 2).reshape(batch_size, self.d_inner, height, width).contiguous()
        else:
            y = y * self.act(z)

        if self.stem_mode == "linear":
            y_lc = y.to(dtype=z.dtype).flatten(2).transpose(1, 2)       # (B, L, d_inner)
            out = self.out_proj(y_lc).transpose(1, 2).reshape(
                batch_size, self.d_model, height, width
            )
        else:  # "conv2d_bn" or "conv1x1"
            out = self.out_proj(y.to(dtype=z.dtype))
        if not input_was_channel_first:
            out = out.permute(0, 2, 3, 1).contiguous()
        return out


__all__ = ["Mamba2SS2D"]
