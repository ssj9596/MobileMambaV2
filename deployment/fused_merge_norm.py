"""CUDA inference-only bidirectional merge + gated RMSNorm kernel.

Preserves the low-precision rounding of the original direction sum. Uses the
original normalization weights/epsilon/gate order; never changes checkpoints.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(P, Z, W, OUT, L:tl.constexpr, D:tl.constexpr, WIDTH:tl.constexpr,
            PS0:tl.constexpr, PS1:tl.constexpr, PS2:tl.constexpr, PS3:tl.constexpr,
            ZS0:tl.constexpr, ZS1:tl.constexpr, ZS2:tl.constexpr, ZS3:tl.constexpr,
            EPS:tl.constexpr, BEFORE:tl.constexpr, BLOCK:tl.constexpr):
    row=tl.program_id(0)
    batch=row//L
    pos=row%L
    col=tl.arange(0,BLOCK)
    mask=col<D
    a=tl.load(P+batch*PS0+pos*PS1+col*PS3,mask=mask,other=0).to(tl.float32)
    b=tl.load(P+batch*PS0+(L-1-pos)*PS1+PS2+col*PS3,mask=mask,other=0).to(tl.float32)
    # torch.add materializes in scan-output dtype before RMSNorm upcasts.
    x=(a+b).to(P.dtype.element_ty).to(tl.float32)
    z=tl.load(Z+batch*ZS0+col*ZS1+(pos//WIDTH)*ZS2+(pos%WIDTH)*ZS3,mask=mask,other=0).to(tl.float32)
    gate=z*tl.sigmoid(z)
    if not BEFORE:
        x=x*gate
    x=tl.where(mask,x,0.)
    variance=tl.sum(x*x,axis=0)/D
    inv=1./tl.sqrt(variance+EPS)
    weight=tl.load(W+col,mask=mask,other=0).to(tl.float32)
    out=(x*inv)*weight
    if BEFORE:
        out=out*gate
    tl.store(OUT+row*D+col,out,mask=mask)


def merge_norm(y_par,z,norm):
    if not y_par.is_cuda or not z.is_cuda:
        raise ValueError("Fused merge/norm requires CUDA tensors")
    if z.ndim != 4 or y_par.ndim != 4:
        raise ValueError("Expected BCHW gates and BLHP scan outputs")
    if y_par.device != z.device or norm.weight.device != z.device:
        raise ValueError("Scan output, gates and normalization weights must share a CUDA device")
    batch,channels,h,w=z.shape
    if y_par.shape[:2] != (batch, h*w) or y_par.numel() != batch*h*w*2*channels:
        raise ValueError("Scan output must contain two directions for every gate channel")
    if norm.weight.numel() != channels:
        raise ValueError("Normalization weights must match the gate channels")
    if torch.is_grad_enabled():
        raise RuntimeError('Fused merge norm is inference-only')
    if norm.group_size not in (None,channels) or norm.bias is not None:
        raise ValueError('Fused merge/norm requires one RMSNorm group without bias')
    paired=y_par.reshape(batch,h*w,2,channels)
    out=torch.empty((batch,h*w,channels),device=z.device,dtype=y_par.dtype)
    with torch.cuda.device(z.device):
        _kernel[(batch*h*w,)](paired,z,norm.weight,out,h*w,channels,w,
                             *paired.stride(),*z.stride(),norm.eps,norm.norm_before_gate,
                             triton.next_power_of_2(channels),num_warps=4)
    return out.transpose(1,2).reshape(batch,channels,h,w)
