#!/usr/bin/env python3
"""Calibrate a frozen policy's input BatchNorm on cached demonstrations."""

import argparse
from copy import deepcopy
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from downstream.metaworld.train import CachedTrajectories
from downstream.policy import SpatialPolicy


def calibrate(checkpoint, cache, out, *, samples=1024, demos=20, seed=17,
              batch_size=64, device="cpu", threads=2):
    checkpoint, cache, out = Path(checkpoint), Path(cache), Path(out)
    if min(samples, demos, batch_size, threads) < 1:
        raise ValueError("samples, demos, batch_size and threads must be positive")
    if out.exists() or out.resolve() == checkpoint.resolve():
        raise FileExistsError("Choose a new output path; the input checkpoint is never overwritten")
    temporary = out.with_name(out.name + ".part")
    if temporary.exists():
        raise FileExistsError(f"Temporary output already exists: {temporary}")
    torch.set_num_threads(threads)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or not all(key in ck for key in ("policy", "epoch", "config")):
        raise ValueError("Expected a training checkpoint containing policy, epoch and config")
    cfg = ck["config"]
    if not isinstance(cfg, dict) or cfg.get("history") != 3:
        raise ValueError("Calibration requires the training configuration with history=3")
    d = CachedTrajectories(cache, 3)
    if cfg.get("model") != d.meta.get("model") or list(cfg.get("feature_shape", [])) != list(d.shape):
        raise ValueError("The feature cache model or shape differs from the training checkpoint")
    # Cache folders may be relocated. Compare extraction settings, not paths.
    for key in ("input_size", "local_attn_window", "extraction_precision", "wavelet_impl", "bidi_use_flip"):
        if key in cfg and key in d.meta and cfg[key] != d.meta[key]:
            raise ValueError(f"Feature cache metadata differs from training: {key}")
    if "history" in d.meta and d.meta["history"] != cfg["history"]:
        raise ValueError("The feature cache history differs from the training checkpoint")
    if demos > len(d.lengths):
        raise ValueError(f"Requested {demos} demonstrations, but the cache has {len(d.lengths)}")
    available = int(d.bounds[demos])
    if samples > available:
        raise ValueError(f"Requested {samples} distinct samples from only {available} frames")
    ids = np.random.default_rng(seed).choice(available, size=samples, replace=False)
    device = torch.device(device)
    model = SpatialPolicy(channels=d.shape[1], history=cfg["history"])
    model.load_state_dict(ck["policy"], strict=True)
    model = model.to(device).eval()
    sums = None
    sumsq = None
    count = 0

    def collect_inputs(_module, inputs):
        nonlocal sums, sumsq, count
        values = inputs[0].detach().double()
        batch_sum = values.sum(dim=0)
        batch_sumsq = values.square().sum(dim=0)
        sums = batch_sum if sums is None else sums + batch_sum
        sumsq = batch_sumsq if sumsq is None else sumsq + batch_sumsq
        count += values.shape[0]

    hook = model.input_bn.register_forward_pre_hook(collect_inputs)
    try:
        loader = DataLoader(Subset(d, ids.tolist()), batch_size=batch_size, shuffle=False, num_workers=0)
        with torch.no_grad():
            for features, proprio, _actions in loader:
                model(features.to(device), proprio.to(device))
    finally:
        hook.remove()
    if count != samples:
        raise RuntimeError(f"Collected {count} frames, expected {samples}")
    mean = sums / count
    variance = (sumsq / count - mean.square()).clamp_min(1e-8)
    if not torch.isfinite(mean).all() or not torch.isfinite(variance).all():
        raise FloatingPointError("Non-finite BatchNorm calibration statistics")
    with torch.no_grad():
        model.input_bn.running_mean.copy_(mean)
        model.input_bn.running_var.copy_(variance)
    # No optimizer update and no reset of num_batches_tracked. Keep config and
    # epoch intact; only the two running-statistic buffers change in the policy.
    state = deepcopy(ck["policy"])
    state["input_bn.running_mean"].copy_(mean.cpu())
    state["input_bn.running_var"].copy_(variance.cpu())
    out.parent.mkdir(parents=True, exist_ok=True)
    handle = temporary.open("xb")
    try:
        with handle:
            torch.save({"policy": state, "epoch": ck["epoch"], "config": cfg}, handle)
        # Publish the completed file atomically without replacing an existing
        # destination, including one created after the initial existence check.
        os.link(temporary, out)
        temporary.unlink()
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    print(f"Calibrated input_bn using {count} frames from the first {demos} demonstrations: {out}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--samples", type=int, default=1024)
    p.add_argument("--demos", type=int, default=20)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    calibrate(**vars(a))


if __name__ == "__main__":
    main()
