"""Benchmark released MobileMambaV2 weights on one CUDA GPU."""

import argparse
from datetime import datetime, timezone
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, help="T1/T2/T4/S6/B1/B2/B4/L1/L2/L3; enhanced: e.g. T1s; distilled: B/L1/L2/L3")
    parser.add_argument("--kind", choices=("classification", "distillation"), default="classification")
    parser.add_argument("--weights", type=Path, help="Override the released checkpoint path")
    parser.add_argument("--device", default="cuda:0", help="Logical CUDA device (respects CUDA_VISIBLE_DEVICES)")
    parser.add_argument("--resolution", type=int, help="Default: classification recipe size or 256 for distilled backbones")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="fp32",
                        help="Explicit parameter/input cast; BF16/FP16 require --optimization original")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--validation-batch-size", type=int, default=2)
    parser.add_argument("--wavelet", choices=("fast", "original"), default="fast")
    parser.add_argument("--scan", choices=("flip", "triton"), default="flip")
    parser.add_argument("--optimization", choices=("original", "optimized"), default="optimized",
                        help="optimized enables fused merge/norm and native-dtype attention")
    parser.add_argument("--no-fuse-bn", action="store_true", help="Explicit unfused reference timing")
    parser.add_argument("--matmul-tf32", choices=("off", "on"), default="off")
    parser.add_argument("--cudnn-tf32", choices=("off", "on"), default="on")
    parser.add_argument("--triton-precision", choices=("tf32", "ieee"), default="tf32")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.optimization == "optimized" and args.precision != "fp32":
        parser.error("The optimized path is validated for FP32 only; use --optimization original for BF16/FP16")
    for field in ("batch_size", "warmup", "iterations", "repeats", "validation_batch_size", "threads"):
        if getattr(args, field) <= 0:
            parser.error(f"--{field.replace('_', '-')} must be positive")
    if args.resolution is not None and args.resolution <= 0:
        parser.error("--resolution must be positive")
    if args.output.exists():
        parser.error("--output already exists; choose a new result path")
    return args


def gpu_snapshot(uuid):
    try:
        fields = "uuid,name,driver_version,memory.used,utilization.gpu,power.draw,clocks.sm,clocks.mem"
        result = subprocess.run(
            ["nvidia-smi", "-i", uuid, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=10,
        )
        return dict(zip(fields.split(","), (item.strip() for item in result.stdout.strip().split(","))))
    except (OSError, subprocess.SubprocessError) as exc:
        return {"unavailable": str(exc)}


def save_result(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run(args, result):
    validation_report = None
    if not args.validation_only:
        with tempfile.TemporaryDirectory(prefix="mobilemambav2-validation-") as temp:
            output = Path(temp) / "validation.json"
            command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:],
                       "--matmul-tf32", "off", "--cudnn-tf32", "off",
                       "--triton-precision", "ieee", "--output", str(output), "--validation-only"]
            completed = subprocess.run(command, capture_output=True, text=True)
            if output.exists():
                validation_report = json.loads(output.read_text())
            if completed.returncode or not validation_report:
                result["validation"] = validation_report or {"status": "failed"}
                raise RuntimeError("IEEE numerical validation failed:\n" + completed.stderr)
    os.environ["TRITON_F32_DEFAULT"] = args.triton_precision
    os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "1" if args.matmul_tf32 == "on" else "0"
    import torch
    import triton
    from util.inference.cuda import build_loaded_model, prepare_cuda_model

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch and an NVIDIA GPU are required")
    torch.cuda.set_device(device)
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = args.matmul_tf32 == "on"
    torch.backends.cudnn.allow_tf32 = args.cudnn_tf32 == "on"
    torch.backends.cudnn.benchmark = True
    properties = torch.cuda.get_device_properties(device)
    uuid = str(properties.uuid)
    result["hardware"] = {
        "device": str(device), "name": properties.name, "uuid": uuid,
        "capability": list(torch.cuda.get_device_capability(device)),
        "total_memory_bytes": properties.total_memory,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "before": gpu_snapshot(uuid),
    }
    result["software"] = {
        "python": platform.python_version(), "torch": torch.__version__,
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "triton": triton.__version__,
    }
    for package in ("mamba-ssm", "timm", "mobilemambav2-fast-haar"):
        try:
            result["software"][package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            result["software"][package] = "not registered"
    result["numerics"] = {
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "triton_fp32_default": str(triton.knobs.language.fp32_default),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "nvidia_tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
    }
    model, recipe = build_loaded_model(args.variant, kind=args.kind, weights=args.weights)
    result["model"] = recipe
    size = args.resolution or recipe["input_size"]
    recipe["timed_input_size"] = size
    recipe["parameters_before_fusion"] = sum(p.numel() for p in model.parameters())
    generator = torch.Generator().manual_seed(0)  # Synthetic input only, unrelated to training.
    validation_input = torch.randn(args.validation_batch_size, 3, size, size, generator=generator).to(device)
    with torch.inference_mode():
        if args.validation_only:
            os.environ["MOBILEMAMBA_BIDI_USE_FLIP"] = "0"
            model = model.to(device).float()
            reference = model(validation_input).float()
            if not torch.isfinite(reference).all().item():
                raise RuntimeError("Original FP32 checkpoint produced non-finite output")
            model = model.cpu()
        else:
            reference = torch.tensor(validation_report.pop("reference_output"), device=device)
        model, backend = prepare_cuda_model(
            model, device=device, precision=args.precision, fast_haar=args.wavelet == "fast",
            fuse_bn=not args.no_fuse_bn, scan=args.scan, optimization=args.optimization,
        )
        result["backend"] = backend
        dtype = next(model.parameters()).dtype
        actual = model(validation_input.to(dtype)).float()
        rtol, atol = {"fp32": (1e-3, 1e-3), "bf16": (5e-2, 5e-2), "fp16": (1e-2, 1e-2)}[args.precision]
        finite = bool(torch.isfinite(actual).all().item())
        difference = (actual - reference).abs() if finite and actual.shape == reference.shape else None
        validation = {
            "reference": "strictly loaded checkpoint, IEEE FP32, original wavelets and Triton scan, unfused BN",
            "batch_size": args.validation_batch_size, "rtol": rtol, "atol": atol,
            "output_shape": list(actual.shape), "finite": finite,
            "max_abs_error": float(difference.max().item()) if difference is not None else None,
            "mean_abs_error": float(difference.mean().item()) if difference is not None else None,
            "passed": False,
        }
        expected_shape = [args.validation_batch_size, recipe["output_dim"]]
        if list(actual.shape) != expected_shape or not validation["finite"]:
            result["validation" if args.validation_only else "timed_path_check"] = validation
            raise RuntimeError(f"Invalid deployed output; expected {expected_shape}")
        if args.validation_only:
            result["validation"] = validation
            validation["numerics"] = result["numerics"]
            validation["deployment_precision"] = args.precision
            torch.testing.assert_close(actual, reference, rtol=rtol, atol=atol)
            validation["passed"] = True
            result["reference_output"] = reference.cpu().tolist()
            result["status"] = "validation_complete"
            return
        result["validation"] = validation_report["validation"]
        result["timed_path_check"] = {
            "reference": validation["reference"], "numerics": result["numerics"],
            "output_shape": validation["output_shape"], "finite": finite,
            "max_abs_error": validation["max_abs_error"], "mean_abs_error": validation["mean_abs_error"],
            "top1_agreement_on_synthetic_inputs": float((actual.argmax(1) == reference.argmax(1)).float().mean().item())
                if args.kind == "classification" else None,
            "note": "Precision check on synthetic inputs; this is not dataset accuracy validation",
        }
        del validation_input, reference, actual
        torch.cuda.empty_cache()
        x = torch.randn(args.batch_size, 3, size, size, device=device, dtype=dtype)
        check = model(x)
        if list(check.shape) != [args.batch_size, recipe["output_dim"]] or not torch.isfinite(check).all().item():
            raise RuntimeError("Invalid output at the timed batch size")
        result["backend"]["output_dtype"] = str(check.dtype)
        del check
        for _ in range(args.warmup):
            model(x)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        durations = []
        for _ in range(args.repeats):
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            for _ in range(args.iterations):
                model(x)
            torch.cuda.synchronize(device)
            durations.append(time.perf_counter() - start)
        rates = [args.batch_size * args.iterations / seconds for seconds in durations]
    result["timing"] = {
        "batch_size": args.batch_size, "warmup": args.warmup, "iterations": args.iterations,
        "repeats": args.repeats, "seconds_per_repeat": durations, "images_per_second": rates,
        "median_images_per_second": statistics.median(rates),
        "min_images_per_second": min(rates), "max_images_per_second": max(rates),
        "median_batch_latency_ms": statistics.median(durations) * 1000 / args.iterations,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "timer": "host perf_counter with CUDA synchronization before/after each repeat",
    }
    result["hardware"]["after"] = gpu_snapshot(uuid)
    result["status"] = "complete"


def main():
    args = parse_args()
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "status": "running",
        "scope": "Synthetic device-resident eager forward; no preprocessing, host transfers or data loading",
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    try:
        run(args, result)
    except Exception as exc:
        result.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        save_result(args.output, result)
        raise
    save_result(args.output, result)
    if args.validation_only:
        return
    print(f"{args.variant}: {result['timing']['median_images_per_second']:.1f} images/s; {args.precision}; batch {args.batch_size}")
    print(f"Result: {args.output}")


if __name__ == "__main__":
    main()
