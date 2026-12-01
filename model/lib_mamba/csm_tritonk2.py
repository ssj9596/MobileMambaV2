import torch
import warnings

WITH_TRITON = True
try:
    import triton
    import triton.language as tl
except Exception:
    WITH_TRITON = False
    warnings.warn("Triton not installed, fall back to PyTorch implementations.")

if WITH_TRITON:
    try:
        from functools import cached_property  # noqa: F401
    except Exception:
        warnings.warn(
            "If you are using Python 3.7, add cached_property support to functools for Triton."
        )


def _validate_scans(scans: int) -> None:
    if scans not in (0, 1, 2):
        raise ValueError(f"k_group=2 only supports scans in (0, 1, 2), got {scans}.")


def cross_scan_fwd(x: torch.Tensor, in_channel_first=True, out_channel_first=True, scans=2):
    _validate_scans(scans)

    if in_channel_first:
        batch_size, channels, height, width = x.shape
        flat = x.reshape(batch_size, channels, height * width)
        if scans == 1:
            y = flat.unsqueeze(1).repeat(1, 2, 1, 1)
        else:
            y = torch.stack([flat, flat.flip(dims=[-1])], dim=1)
    else:
        batch_size, height, width, channels = x.shape
        flat = x.reshape(batch_size, height * width, channels)
        if scans == 1:
            y = flat.unsqueeze(2).repeat(1, 1, 2, 1)
        else:
            y = torch.stack([flat, flat.flip(dims=[1])], dim=2)

    if in_channel_first and (not out_channel_first):
        y = y.permute(0, 3, 1, 2).contiguous()
    elif (not in_channel_first) and out_channel_first:
        y = y.permute(0, 2, 3, 1).contiguous()

    return y


def cross_merge_fwd(y: torch.Tensor, in_channel_first=True, out_channel_first=True, scans=2):
    _validate_scans(scans)

    if out_channel_first:
        batch_size, branches, channels, height, width = y.shape
        if branches != 2:
            raise ValueError(f"k_group=2 expects 2 branches, got {branches}.")
        y = y.reshape(batch_size, branches, channels, -1)
        if scans == 1:
            y = y.sum(dim=1)
        else:
            y = y[:, 0] + y[:, 1].flip(dims=[-1])
    else:
        batch_size, height, width, branches, channels = y.shape
        if branches != 2:
            raise ValueError(f"k_group=2 expects 2 branches, got {branches}.")
        y = y.reshape(batch_size, -1, branches, channels)
        if scans == 1:
            y = y.sum(dim=2)
        else:
            y = y[:, :, 0] + y[:, :, 1].flip(dims=[1])

    if in_channel_first and (not out_channel_first):
        y = y.permute(0, 2, 1).contiguous()
    elif (not in_channel_first) and out_channel_first:
        y = y.permute(0, 2, 1).contiguous()

    return y


def cross_scan1b1_fwd(x: torch.Tensor, in_channel_first=True, out_channel_first=True, scans=2):
    _validate_scans(scans)

    if in_channel_first:
        batch_size, branches, channels, height, width = x.shape
        if branches != 2:
            raise ValueError(f"k_group=2 one_by_one expects 2 branches, got {branches}.")
        flat0 = x[:, 0].reshape(batch_size, channels, height * width)
        flat1 = x[:, 1].reshape(batch_size, channels, height * width)
        if scans != 1:
            flat1 = flat1.flip(dims=[-1])
        y = torch.stack([flat0, flat1], dim=1)
    else:
        batch_size, height, width, branches, channels = x.shape
        if branches != 2:
            raise ValueError(f"k_group=2 one_by_one expects 2 branches, got {branches}.")
        flat0 = x[:, :, :, 0].reshape(batch_size, height * width, channels)
        flat1 = x[:, :, :, 1].reshape(batch_size, height * width, channels)
        if scans != 1:
            flat1 = flat1.flip(dims=[1])
        y = torch.stack([flat0, flat1], dim=2)

    if in_channel_first and (not out_channel_first):
        y = y.permute(0, 3, 1, 2).contiguous()
    elif (not in_channel_first) and out_channel_first:
        y = y.permute(0, 2, 3, 1).contiguous()

    return y


def cross_merge1b1_fwd(y: torch.Tensor, in_channel_first=True, out_channel_first=True, scans=2):
    _validate_scans(scans)

    if out_channel_first:
        batch_size, branches, channels, height, width = y.shape
        if branches != 2:
            raise ValueError(f"k_group=2 one_by_one expects 2 branches, got {branches}.")
        y = y.reshape(batch_size, branches, channels, -1)
        first = y[:, 0]
        second = y[:, 1] if scans == 1 else y[:, 1].flip(dims=[-1])
        y = torch.stack([first, second], dim=1)
    else:
        batch_size, height, width, branches, channels = y.shape
        if branches != 2:
            raise ValueError(f"k_group=2 one_by_one expects 2 branches, got {branches}.")
        y = y.reshape(batch_size, -1, branches, channels)
        first = y[:, :, 0]
        second = y[:, :, 1] if scans == 1 else y[:, :, 1].flip(dims=[1])
        y = torch.stack([first, second], dim=2)

    if out_channel_first and (not in_channel_first):
        y = y.permute(0, 3, 1, 2).contiguous()
    elif (not out_channel_first) and in_channel_first:
        y = y.permute(0, 2, 3, 1).contiguous()

    return y


class CrossScan(torch.nn.Module):
    def __init__(self, in_channel_first=True, out_channel_first=True, one_by_one=False, scans=2):
        super().__init__()
        self.in_channel_first = in_channel_first
        self.out_channel_first = out_channel_first
        self.one_by_one = one_by_one
        self.scans = scans

    def forward(self, x: torch.Tensor):
        if self.one_by_one:
            if self.in_channel_first:
                batch_size, branches, channels, height, width = x.shape
            else:
                batch_size, height, width, branches, channels = x.shape
            if branches != 2:
                raise ValueError(f"k_group=2 one_by_one expects 2 branches, got {branches}.")
        else:
            if self.in_channel_first:
                batch_size, channels, height, width = x.shape
            else:
                batch_size, height, width, channels = x.shape
        self.shape = (batch_size, channels, height, width)

        fn = cross_scan1b1_fwd if self.one_by_one else cross_scan_fwd
        return fn(x, self.in_channel_first, self.out_channel_first, self.scans)

    def backward(self, ys: torch.Tensor):
        batch_size, channels, height, width = self.shape
        ys = ys.view(batch_size, -1, channels, height, width) if self.out_channel_first else ys.view(batch_size, height, width, -1, channels)
        fn = cross_merge1b1_fwd if self.one_by_one else cross_merge_fwd
        y = fn(ys, self.in_channel_first, self.out_channel_first, self.scans)

        if self.one_by_one:
            y = y.view(batch_size, 2, -1, height, width) if self.in_channel_first else y.view(batch_size, height, width, 2, -1)
        else:
            y = y.view(batch_size, -1, height, width) if self.in_channel_first else y.view(batch_size, height, width, -1)
        return y


class CrossMerge(torch.nn.Module):
    def __init__(self, in_channel_first=True, out_channel_first=True, one_by_one=False, scans=2):
        super().__init__()
        self.in_channel_first = in_channel_first
        self.out_channel_first = out_channel_first
        self.one_by_one = one_by_one
        self.scans = scans

    def forward(self, ys: torch.Tensor):
        if not self.out_channel_first:
            batch_size, height, width, branches, channels = ys.shape
        else:
            batch_size, branches, channels, height, width = ys.shape
        if branches != 2:
            raise ValueError(f"k_group=2 expects 2 branches, got {branches}.")
        self.shape = (batch_size, channels, height, width)

        fn = cross_merge1b1_fwd if self.one_by_one else cross_merge_fwd
        return fn(ys, self.in_channel_first, self.out_channel_first, self.scans)

    def backward(self, x: torch.Tensor):
        batch_size, channels, height, width = self.shape

        if not self.one_by_one:
            if self.in_channel_first:
                x = x.view(batch_size, channels, height, width)
            else:
                x = x.view(batch_size, height, width, channels)
        else:
            if self.in_channel_first:
                x = x.view(batch_size, 2, channels, height, width)
            else:
                x = x.view(batch_size, height, width, 2, channels)

        fn = cross_scan1b1_fwd if self.one_by_one else cross_scan_fwd
        x = fn(x, self.in_channel_first, self.out_channel_first, self.scans)
        x = x.view(batch_size, 2, channels, height, width) if self.out_channel_first else x.view(batch_size, height, width, 2, channels)
        return x


class CrossScanF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, in_channel_first=True, out_channel_first=True, one_by_one=False, scans=2):
        ctx.in_channel_first = in_channel_first
        ctx.out_channel_first = out_channel_first
        ctx.one_by_one = one_by_one
        ctx.scans = scans

        if one_by_one:
            if in_channel_first:
                batch_size, branches, channels, height, width = x.shape
            else:
                batch_size, height, width, branches, channels = x.shape
            if branches != 2:
                raise ValueError(f"k_group=2 one_by_one expects 2 branches, got {branches}.")
        else:
            if in_channel_first:
                batch_size, channels, height, width = x.shape
            else:
                batch_size, height, width, channels = x.shape
        ctx.shape = (batch_size, channels, height, width)

        fn = cross_scan1b1_fwd if one_by_one else cross_scan_fwd
        return fn(x, in_channel_first, out_channel_first, scans)

    @staticmethod
    def backward(ctx, ys: torch.Tensor):
        batch_size, channels, height, width = ctx.shape
        ys = ys.view(batch_size, -1, channels, height, width) if ctx.out_channel_first else ys.view(batch_size, height, width, -1, channels)
        fn = cross_merge1b1_fwd if ctx.one_by_one else cross_merge_fwd
        y = fn(ys, ctx.in_channel_first, ctx.out_channel_first, ctx.scans)

        if ctx.one_by_one:
            y = y.view(batch_size, 2, -1, height, width) if ctx.in_channel_first else y.view(batch_size, height, width, 2, -1)
        else:
            y = y.view(batch_size, -1, height, width) if ctx.in_channel_first else y.view(batch_size, height, width, -1)
        return y, None, None, None, None


class CrossMergeF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ys: torch.Tensor, in_channel_first=True, out_channel_first=True, one_by_one=False, scans=2):
        ctx.in_channel_first = in_channel_first
        ctx.out_channel_first = out_channel_first
        ctx.one_by_one = one_by_one
        ctx.scans = scans

        if out_channel_first:
            batch_size, branches, channels, height, width = ys.shape
        else:
            batch_size, height, width, branches, channels = ys.shape
        if branches != 2:
            raise ValueError(f"k_group=2 expects 2 branches, got {branches}.")
        ctx.shape = (batch_size, channels, height, width)

        fn = cross_merge1b1_fwd if one_by_one else cross_merge_fwd
        return fn(ys, in_channel_first, out_channel_first, scans)

    @staticmethod
    def backward(ctx, x: torch.Tensor):
        batch_size, channels, height, width = ctx.shape

        if not ctx.one_by_one:
            if ctx.in_channel_first:
                x = x.view(batch_size, channels, height, width)
            else:
                x = x.view(batch_size, height, width, channels)
        else:
            if ctx.in_channel_first:
                x = x.view(batch_size, 2, channels, height, width)
            else:
                x = x.view(batch_size, height, width, 2, channels)

        fn = cross_scan1b1_fwd if ctx.one_by_one else cross_scan_fwd
        x = fn(x, ctx.in_channel_first, ctx.out_channel_first, ctx.scans)
        x = x.view(batch_size, 2, channels, height, width) if ctx.out_channel_first else x.view(batch_size, height, width, 2, channels)
        return x, None, None, None, None


@triton.jit
def triton_cross_scan_flex_k2(
    x,
    y,
    x_layout: tl.constexpr,
    y_layout: tl.constexpr,
    operation: tl.constexpr,
    scans: tl.constexpr,
    BC: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
    DC: tl.constexpr,
    DH: tl.constexpr,
    DW: tl.constexpr,
    NH: tl.constexpr,
    NW: tl.constexpr,
):
    pid_hw, pid_c, pid_b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    pid_h = pid_hw // NW
    pid_w = pid_hw % NW

    mask_h = (pid_h * BH + tl.arange(0, BH)) < DH
    mask_w = (pid_w * BW + tl.arange(0, BW)) < DW
    mask_hw = mask_h[:, None] & mask_w[None, :]
    active_channels = min(DC - pid_c * BC, BC)

    route_fwd = pid_h * BH * DW + tl.arange(0, BH)[:, None] * DW + pid_w * BW + tl.arange(0, BW)[None, :]
    route_rev = (
        (NH - pid_h - 1) * BH * DW
        + (BH - 1 - tl.arange(0, BH)[:, None]) * DW
        + (NW - pid_w - 1) * BW
        + (BW - 1 - tl.arange(0, BW)[None, :])
        + (DH - NH * BH) * DW
        + (DW - NW * BW)
    )
    if scans == 1:
        route_rev = route_fwd

    plane_size = DC * DH * DW

    y_base = y + pid_b * 2 * plane_size + (pid_c * BC * DH * DW if y_layout == 0 else pid_c * BC)
    if y_layout == 0:
        p_y1 = y_base + route_fwd
        p_y2 = y_base + plane_size + route_rev
    else:
        p_y1 = y_base + route_fwd * 2 * DC
        p_y2 = y_base + DC + route_rev * 2 * DC

    x_base = x + pid_b * plane_size + (pid_c * BC * DH * DW if x_layout == 0 else pid_c * BC)
    if x_layout == 0:
        p_x = x_base + route_fwd
    else:
        p_x = x_base + route_fwd * DC

    for channel_index in range(active_channels):
        x_offset = channel_index * DH * DW if x_layout == 0 else channel_index
        y_offset = channel_index * DH * DW if y_layout == 0 else channel_index
        if operation == 0:
            value = tl.load(p_x + x_offset, mask=mask_hw)
            tl.store(p_y1 + y_offset, value, mask=mask_hw)
            tl.store(p_y2 + y_offset, value, mask=mask_hw)
        else:
            y1 = tl.load(p_y1 + y_offset, mask=mask_hw)
            y2 = tl.load(p_y2 + y_offset, mask=mask_hw)
            tl.store(p_x + x_offset, y1 + y2, mask=mask_hw)


class CrossScanTritonFk2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, in_channel_first=True, out_channel_first=True, one_by_one=False, scans=2):
        if one_by_one:
            raise RuntimeError("CrossScanTritonFk2 does not support one_by_one=True.")

        if in_channel_first:
            batch_size, channels, height, width = x.shape
        else:
            batch_size, height, width, channels = x.shape
        batch_size, channels, height, width = int(batch_size), int(channels), int(height), int(width)

        block_c, block_h, block_w = 1, 32, 32
        num_h = triton.cdiv(height, block_h)
        num_w = triton.cdiv(width, block_w)
        num_c = triton.cdiv(channels, block_c)

        ctx.in_channel_first = in_channel_first
        ctx.out_channel_first = out_channel_first
        ctx.scans = scans
        ctx.shape = (batch_size, channels, height, width)
        ctx.triton_shape = (block_c, block_h, block_w, num_c, num_h, num_w)

        y = x.new_empty((batch_size, 2, channels, height * width)) if out_channel_first else x.new_empty((batch_size, height * width, 2, channels))
        triton_cross_scan_flex_k2[(num_h * num_w, num_c, batch_size)](
            x.contiguous(),
            y,
            0 if in_channel_first else 1,
            0 if out_channel_first else 1,
            0,
            scans,
            block_c,
            block_h,
            block_w,
            channels,
            height,
            width,
            num_h,
            num_w,
        )
        return y

    @staticmethod
    def backward(ctx, y: torch.Tensor):
        batch_size, channels, height, width = ctx.shape
        block_c, block_h, block_w, num_c, num_h, num_w = ctx.triton_shape
        if ctx.in_channel_first:
            x = y.new_empty((batch_size, channels, height, width))
        else:
            x = y.new_empty((batch_size, height, width, channels))

        triton_cross_scan_flex_k2[(num_h * num_w, num_c, batch_size)](
            x,
            y.contiguous(),
            0 if ctx.in_channel_first else 1,
            0 if ctx.out_channel_first else 1,
            1,
            ctx.scans,
            block_c,
            block_h,
            block_w,
            channels,
            height,
            width,
            num_h,
            num_w,
        )
        return x, None, None, None, None


class CrossMergeTritonFk2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y: torch.Tensor, in_channel_first=True, out_channel_first=True, one_by_one=False, scans=2):
        if one_by_one:
            raise RuntimeError("CrossMergeTritonFk2 does not support one_by_one=True.")

        if out_channel_first:
            batch_size, branches, channels, height, width = y.shape
        else:
            batch_size, height, width, branches, channels = y.shape
        if branches != 2:
            raise ValueError(f"k_group=2 expects 2 branches, got {branches}.")
        batch_size, channels, height, width = int(batch_size), int(channels), int(height), int(width)

        block_c, block_h, block_w = 1, 32, 32
        num_h = triton.cdiv(height, block_h)
        num_w = triton.cdiv(width, block_w)
        num_c = triton.cdiv(channels, block_c)

        ctx.in_channel_first = in_channel_first
        ctx.out_channel_first = out_channel_first
        ctx.scans = scans
        ctx.shape = (batch_size, channels, height, width)
        ctx.triton_shape = (block_c, block_h, block_w, num_c, num_h, num_w)

        x = y.new_empty((batch_size, channels, height * width)) if in_channel_first else y.new_empty((batch_size, height * width, channels))
        triton_cross_scan_flex_k2[(num_h * num_w, num_c, batch_size)](
            x,
            y.contiguous(),
            0 if in_channel_first else 1,
            0 if out_channel_first else 1,
            1,
            scans,
            block_c,
            block_h,
            block_w,
            channels,
            height,
            width,
            num_h,
            num_w,
        )
        return x

    @staticmethod
    def backward(ctx, x: torch.Tensor):
        batch_size, channels, height, width = ctx.shape
        block_c, block_h, block_w, num_c, num_h, num_w = ctx.triton_shape
        y = x.new_empty((batch_size, 2, channels, height, width)) if ctx.out_channel_first else x.new_empty((batch_size, height, width, 2, channels))

        triton_cross_scan_flex_k2[(num_h * num_w, num_c, batch_size)](
            x.contiguous(),
            y,
            0 if ctx.in_channel_first else 1,
            0 if ctx.out_channel_first else 1,
            0,
            ctx.scans,
            block_c,
            block_h,
            block_w,
            channels,
            height,
            width,
            num_h,
            num_w,
        )
        return y, None, None, None, None


def _can_use_triton(tensor: torch.Tensor, one_by_one: bool, force_torch: bool) -> bool:
    return WITH_TRITON and tensor.is_cuda and (not one_by_one) and (not force_torch)


def cross_scan_fn_k2(x: torch.Tensor, in_channel_first=True, out_channel_first=True, one_by_one=False, scans=2, force_torch=False):
    fn = CrossScanTritonFk2 if _can_use_triton(x, one_by_one, force_torch) else CrossScanF
    return fn.apply(x, in_channel_first, out_channel_first, one_by_one, scans)


def cross_merge_fn_k2(y: torch.Tensor, in_channel_first=True, out_channel_first=True, one_by_one=False, scans=2, force_torch=False):
    fn = CrossMergeTritonFk2 if _can_use_triton(y, one_by_one, force_torch) else CrossMergeF
    return fn.apply(y, in_channel_first, out_channel_first, one_by_one, scans)


def cross_scan_fn_k2_torch(x: torch.Tensor, in_channel_first=True, out_channel_first=True, one_by_one=False, scans=2, force_torch=False):
    del force_torch
    cross_scan = CrossScan(in_channel_first, out_channel_first, one_by_one, scans)
    return cross_scan(x)


def cross_merge_fn_k2_torch(y: torch.Tensor, in_channel_first=True, out_channel_first=True, one_by_one=False, scans=2, force_torch=False):
    del force_torch
    cross_merge = CrossMerge(in_channel_first, out_channel_first, one_by_one, scans)
    return cross_merge(y)
