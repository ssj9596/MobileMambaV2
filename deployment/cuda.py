"""CUDA deployment: strict loading, Fast Haar, BN and merge/norm fusion.

Training constructors are unchanged. Call the returned model inside
``torch.inference_mode()``. Inputs must already be normalized NCHW tensors on
the selected CUDA device, in the requested precision. This module intentionally
does not enable torch.compile, CUDA Graphs, or alternative SSD implementations.
"""

from argparse import Namespace
from contextlib import contextmanager
from copy import deepcopy
from importlib import import_module, metadata
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
CLASSIFICATION_VARIANTS = (
    "T1", "T1s", "T2", "T2s", "T4", "T4s", "S6", "S6s",
    "B1", "B1s", "B2", "B2s", "B4", "B4s", "L1", "L2", "L3",
)
DISTILLATION_VARIANTS = ("B", "L1", "L2", "L3")


def _check_precision_mode(precision, optimization):
    if optimization == "optimized" and precision != "fp32":
        raise ValueError(
            "The optimized CUDA path is validated for FP32 only. "
            "For BF16/FP16 select optimization='original' "
            "(CLI: --optimization original); no precision fallback is applied."
        )


@contextmanager
def _environment(name, value):
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


def build_loaded_model(variant, *, kind="classification", weights=None):
    """Return an unfused FP32 CPU model and its recipe, with strict loading.

Classification checkpoints may contain ``net_E`` (preferred), ``net``, or a
plain state dictionary. DINOv3 backbones use their released state dictionary.
No keys are dropped and no missing weights are initialized silently.
"""
    import torch
    from model import get_model

    variants = CLASSIFICATION_VARIANTS if kind == "classification" else DISTILLATION_VARIANTS
    if kind not in ("classification", "distillation") or variant not in variants:
        raise ValueError(f"Unsupported {kind} variant: {variant!r}")
    config_name = variant.lower().replace("-", "_")
    if kind == "distillation":
        config_name = {"B": "b4", "L1": "l1", "L2": "l2", "L3": "l3"}[variant]
    recipe = import_module("configs.mobilemambav2." + config_name)
    cfg = Namespace(**deepcopy(vars(recipe.model)))
    cfg.model_kwargs.update(checkpoint_path="", pretrained=False, fuse=False)
    if kind == "distillation":
        cfg.model_kwargs.update(num_classes=0, local_attn_window=(8, 8, 8))
    filename = f"mobilemambav2_{variant.lower()}" + ("_dinov3" if kind == "distillation" else "") + ".pth"
    path = Path(weights).expanduser() if weights is not None else ROOT / "weights" / kind / variant / filename
    path = path.resolve(strict=True)
    # Explicit original kernels for an unfused reference; do not change process
    # defaults used by a later training constructor.
    with _environment("MOBILEMAMBA_WAVELET_IMPL", "orig"):
        model = get_model(cfg)
    state = torch.load(path, map_location="cpu", weights_only=True)
    checkpoint_key = "state_dict"
    if isinstance(state, dict):
        for key in ("net_E", "net", "state_dict"):
            if key in state and isinstance(state[key], dict):
                state, checkpoint_key = state[key], key
                break
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Checkpoint does not contain a state dictionary: {path}")
    if all(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False)
    return model, {
        "variant": variant, "kind": kind, "weights": str(path),
        "checkpoint_key": checkpoint_key, "strict_load": True,
        "config": f"configs/mobilemambav2/{config_name}.py",
        "input_size": int(recipe.size) if kind == "classification" else 256,
        "output_dim": int(cfg.model_kwargs["num_classes"] or cfg.model_kwargs["embed_dim"][-1]),
        "attention_windows": list(cfg.model_kwargs["local_attn_window"]),
    }


def _load_fast_haar(device):
    import torch

    path = os.environ.get("MOBILEMAMBA_WTCONV_PATH")
    if path and path not in sys.path:
        sys.path.insert(0, path)
    try:
        haar = import_module("fast_wtconv.cuda_haar.haar_cuda")
        for name in ("haar2d", "ihaar2d", "haar2d_double", "ihaar2d_double"):
            if not callable(getattr(haar, name, None)):
                raise ImportError(f"The installed WTConv does not expose {name}")
        # Build/test outside timing. The upstream kernel autodetection otherwise
        # reads physical GPU 0, which may differ from the selected device.
        major, minor = torch.cuda.get_device_capability(device)
        build_path = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
        with _environment("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}"), _environment("PATH", build_path):
            with torch.cuda.device(device), torch.inference_mode():
                sample = torch.zeros(1, 1, 4, 4, device=device)
                output = haar.ihaar2d(haar.haar2d(sample), output_size=(4, 4))
                torch.cuda.synchronize(device)
                if output.shape != sample.shape or not torch.isfinite(output).all().item():
                    raise RuntimeError("Fast Haar CUDA probe returned invalid output")
    except Exception as exc:
        raise RuntimeError(
            "Fast Haar is required by the CUDA deployment backend. Install the "
            "compatible pinned kernels with `python tools/install_fast_haar.py` "
            "and provide a CUDA toolkit with nvcc plus a C++ compiler. "
            "No slower backend was selected automatically. "
            f"Original error: {exc}"
        ) from exc
    try:
        version = metadata.version("mobilemambav2-fast-haar")
    except metadata.PackageNotFoundError:
        version = "external (MOBILEMAMBA_WTCONV_PATH or Python path)"
    return haar, version


def prepare_cuda_model(model, *, device="cuda:0", precision="fp32", fast_haar=True,
                       fuse_bn=True, scan="flip", optimization="optimized"):
    """Prepare a strictly loaded CPU model, and return model plus backend details.

    Defaults enable Fast Haar, BN fusion, fused direction-merge/RMSNorm and
    native-dtype attention. ``optimization='original'`` disables the latter two
    for comparison. Both modes retain the stock fused Mamba2 SSD implementation.
    Only original mode uses the process-wide scan setting; optimized mode binds
    flip scanning to this instance without changing the training scan default.
"""
    _check_precision_mode(precision, optimization)
    import torch
    from model.mobilemamba.mobilemamba import MBWTConv2d, replace_batchnorm

    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA deployment requires a CUDA-enabled PyTorch and NVIDIA GPU")
    if precision not in ("fp32", "bf16", "fp16") or scan not in ("flip", "triton"):
        raise ValueError("Use fp32/bf16/fp16 precision and flip/triton scan")
    if optimization not in ("original", "optimized"):
        raise ValueError("optimization must be original or optimized")
    if optimization == "optimized" and scan != "flip":
        raise ValueError("Optimized direction-merge requires --scan flip; use original mode for Triton-scan comparisons")
    with torch.cuda.device(device):
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("The selected GPU does not support BF16")
    if any(parameter.device.type != "cpu" for parameter in model.parameters()):
        raise ValueError("Prepare the CPU model before moving it to CUDA")
    if getattr(model, "_cuda_deployment_ready", False):
        raise ValueError("This model was already prepared; load a fresh checkpoint")
    model.eval().requires_grad_(False)
    wavelets = [module for module in model.modules() if isinstance(module, MBWTConv2d)]
    haar, haar_version = (None, None)
    if fast_haar:
        if any(module.wt_levels not in (1, 2, 3, 4, 5) for module in wavelets):
            raise ValueError("Fast Haar requires one to five wavelet levels; no fallback is allowed")
        if any(tuple(module.wt_filter.shape[-2:]) != (2, 2) for module in wavelets):
            raise ValueError("Fast Haar supports the released db1/Haar wavelets only")
        haar, haar_version = _load_fast_haar(device)
    for module in wavelets:
        module._wavelet_impl = "fast" if fast_haar else "orig"
        module._haar_module = haar
    bn_before = sum(isinstance(module, torch.nn.modules.batchnorm._BatchNorm) for module in model.modules())
    if fuse_bn:
        replace_batchnorm(model)
    bn_after = sum(isinstance(module, torch.nn.modules.batchnorm._BatchNorm) for module in model.modules())
    if fuse_bn and bn_after:
        raise RuntimeError(f"BatchNorm fusion left {bn_after} unfused modules")
    applied = {"fused_merge_norm": 0, "native_attention": 0}
    if optimization == "optimized":
        from .optimized import apply_inference_optimizations
        applied = apply_inference_optimizations(model)
    else:
        os.environ["MOBILEMAMBA_BIDI_USE_FLIP"] = "1" if scan == "flip" else "0"
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]
    model = model.to(device=device, dtype=dtype).eval().requires_grad_(False)
    model._cuda_deployment_ready = True
    return model, {
        "precision": precision, "parameter_dtypes": sorted({str(p.dtype) for p in model.parameters()}),
        "input_dtype": str(dtype), "autocast": False,
        "attention_compute_dtype": str(dtype) if applied["native_attention"] or torch.cuda.get_device_capability(device)[0] >= 9 else "torch.float32",
        "ssd_note": "Stock fused Mamba2 scan; state exponential and internal accumulation may use FP32",
        "wavelet": "fast_haar" if fast_haar else "original", "wavelet_modules": len(wavelets),
        "fast_haar_package": haar_version, "batchnorm_fused": fuse_bn,
        "batchnorm_before": bn_before, "batchnorm_after": bn_after,
        "scan": scan, "ssd": "mamba_chunk_scan_combined (both directions)",
        "optimization": optimization, "applied_optimizations": applied,
        "torch_compile": False, "cuda_graph": False,
    }


def load_cuda_model(variant, *, kind="classification", weights=None, device="cuda:0",
                    precision="fp32", optimization="optimized"):
    """Load released weights and enable the default CUDA inference accelerators."""
    _check_precision_mode(precision, optimization)
    model, recipe = build_loaded_model(variant, kind=kind, weights=weights)
    model, backend = prepare_cuda_model(model, device=device, precision=precision, optimization=optimization)
    model.deployment_info = dict(recipe, **backend)
    return model
