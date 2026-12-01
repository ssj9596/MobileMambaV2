#!/usr/bin/env python3
"""Measure batch-one CPU/Metal latency with a complete MobileMambaV2 model.

The runtime is eager PyTorch with native CPU/Metal operators and a complete
Torch SSD scan. Timings describe this runtime and the reported thread settings.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import runpy
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/mobilemambav2/s6.py")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", choices=("cpu", "mps"), default="mps")
    p.add_argument("--size", type=int, help="Defaults to the config's native input resolution")
    p.add_argument("--threads", type=int, default=1, help="CPU intra-op threads")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--no-fuse", action="store_true")
    p.add_argument("--skip-validation", action="store_true",
                   help="Skip CPU/Metal output agreement check before timing")
    p.add_argument("--output", type=Path, help="Optional JSON timing report")
    args = p.parse_args()
    if min(args.threads, args.iterations, args.repeats) < 1 or args.warmup < 0:
        p.error("threads, iterations and repeats must be positive; warmup must be nonnegative")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        p.error("Unset PYTORCH_ENABLE_MPS_FALLBACK to prevent CPU fallback during Metal timing")
    import torch
    from deployment.m4 import load_model, synchronize
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    size = args.size or runpy.run_path(args.config)["size"]
    if size < 1:
        p.error("size must be positive")
    net = load_model(args.config, args.checkpoint, device="cpu", ema=not args.no_ema, fuse=False)
    x_cpu = torch.randn(1, 3, size, size)
    validation = {"passed": None, "reference": "CPU FP32 before BN fusion"}
    with torch.inference_mode():
        if not args.skip_validation:
            reference = net(x_cpu)
            if not torch.isfinite(reference).all():
                raise RuntimeError("CPU reference output contains non-finite values")
        if not args.no_fuse:
            from model.mobilemamba.mobilemamba import replace_batchnorm
            replace_batchnorm(net)
        net = net.to(args.device)
        x = x_cpu.to(args.device)
        output = net(x)
        synchronize(args.device)
        if not torch.isfinite(output).all():
            raise RuntimeError("Deployment output contains non-finite values")
        if not args.skip_validation:
            result = output.cpu()
            torch.testing.assert_close(result, reference, rtol=2e-3, atol=2e-3)
            validation.update(passed=True, max_absolute_error=(result-reference).abs().max().item(),
                              top1_matches=bool(result.argmax(-1).eq(reference.argmax(-1)).all()))
        for _ in range(args.warmup):
            net(x)
        synchronize(args.device)
        repeats = []
        for _ in range(args.repeats):
            samples = []
            for _ in range(args.iterations):
                synchronize(args.device)
                start = time.perf_counter()
                net(x)
                synchronize(args.device)
                samples.append((time.perf_counter() - start) * 1000)
            repeats.append({"median_ms": statistics.median(samples),
                            "mean_ms": statistics.mean(samples), "samples_ms": samples})
    chip = platform.processor()
    if platform.system() == "Darwin":
        chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    report = {
        "backend": "PyTorch eager, complete Torch SSD", "device": args.device,
        "hardware": chip, "os": platform.platform(), "pytorch": torch.__version__,
        "dtype": "float32", "batch_size": 1, "resolution": size,
        "cpu_threads": args.threads, "bn_fused": not args.no_fuse,
        "checkpoint": str(args.checkpoint), "config": args.config,
        "warmup": args.warmup, "iterations": args.iterations,
        "latency_ms": statistics.median(r["median_ms"] for r in repeats),
        "timing_scope": "synchronized model forward; excludes input creation, transfer and preprocessing",
        "validation": validation, "repeats": repeats,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    summary = {k: v for k, v in report.items() if k != "repeats"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
