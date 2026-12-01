#!/usr/bin/env python3
"""Extract frozen spatial features and actions from CortexBench demonstrations."""

import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .encoder import WEIGHTS, WINDOWS, SpatialEncoder


class Found(Exception):
    def __init__(self, item):
        self.item = item


class FirstDemo(pickle._Unpickler):
    dispatch = pickle._Unpickler.dispatch.copy()

    def load_setitems(self):
        super().load_setitems()
        if self.stack and isinstance(self.stack[-1], dict):
            d = self.stack[-1]
            if "images" in d and "actions" in d and "env_infos" in d:
                raise Found(d)

    dispatch[pickle.SETITEMS[0]] = load_setitems


def preprocess(images, size, device):
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"Bad RGB batch: {images.shape}, {images.dtype}")
    x = (
        torch.from_numpy(np.ascontiguousarray(images))
        .permute(0, 3, 1, 2)
        .to(device=device, dtype=torch.float32)
        .div_(255)
    )
    if tuple(x.shape[-2:]) != (size, size):
        x = F.interpolate(
            x, size=(size, size), mode="bilinear", align_corners=False, antialias=True
        )
    mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=sorted(WEIGHTS), required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--size", type=int, default=384)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-demos", type=int, default=25)
    p.add_argument("--max-frames-per-demo", type=int, default=0)
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    a = p.parse_args()
    os.environ.setdefault("MOBILEMAMBA_BIDI_USE_FLIP", "1")
    if (
        a.size <= 0
        or a.batch_size <= 0
        or a.max_demos <= 0
        or a.max_frames_per_demo < 0
    ):
        raise ValueError("Invalid extraction arguments")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out = a.out_dir / "features.f16"
    meta = a.out_dir / "metadata.json"
    arrays = a.out_dir / "trajectory_arrays.npz"
    temp = a.out_dir / "features.f16.part"
    if any(x.exists() for x in (out, meta, arrays, temp)):
        raise FileExistsError(
            "Output directory already contains extraction results or partial data"
        )
    if a.max_demos == 1:
        try:
            with a.data.open("rb") as f:
                FirstDemo(f).load()
            raise RuntimeError("No demonstration found")
        except Found as e:
            demos = [e.item]
    else:
        with a.data.open("rb") as f:
            demos = pickle.load(f)
        if not isinstance(demos, (list, tuple)):
            raise ValueError("Expected list of trajectories")
        demos = demos[: a.max_demos]
    if not demos:
        raise ValueError("No demonstrations")
    lens = []
    acts = []
    props = []
    for i, d in enumerate(demos):
        im = np.asarray(d["images"])
        act = np.asarray(d["actions"])
        pr = np.asarray(d["env_infos"]["gripper_proprio"])
        n = len(im)
        if (
            im.dtype != np.uint8
            or im.ndim != 4
            or im.shape[-1] != 3
            or act.shape != (n, 4)
            or pr.shape != (n, 4)
        ):
            raise ValueError(f"Bad trajectory {i}: {im.shape}/{act.shape}/{pr.shape}")
        n = min(n, a.max_frames_per_demo) if a.max_frames_per_demo else n
        lens.append(n)
        acts.append(act[:n].astype(np.float32))
        props.append(pr[:n].astype(np.float32))
    total = sum(lens)
    device = torch.device(a.device)
    model = SpatialEncoder(a.model, device)
    mapping = None
    offset = 0
    shape = None
    with (
        torch.inference_mode(),
        torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=(a.precision == "bf16"),
        ),
    ):
        for i, (d, n) in enumerate(zip(demos, lens)):
            for j in range(0, n, a.batch_size):
                images = np.asarray(d["images"][j : min(j + a.batch_size, n)])
                y = model(preprocess(images, a.size, device)).float()
                if not torch.isfinite(y).all():
                    raise RuntimeError(f"Nonfinite features in demo {i}")
                v = y.cpu().numpy().astype(np.float16)
                if mapping is None:
                    shape = (total, *v.shape[1:])
                    mapping = np.memmap(temp, mode="w+", dtype=np.float16, shape=shape)
                if tuple(v.shape[1:]) != tuple(shape[1:]):
                    raise RuntimeError("Feature shape changed")
                mapping[offset : offset + len(v)] = v
                offset += len(v)
            mapping.flush()
            print(f"demo {i + 1}/{len(demos)} frames {offset}/{total}", flush=True)
    if offset != total:
        raise RuntimeError("Incomplete feature cache")
    mapping.flush()
    del mapping
    os.replace(temp, out)
    np.savez(
        arrays,
        actions=np.concatenate(acts),
        proprio=np.concatenate(props),
        lengths=np.array(lens, dtype=np.int32),
    )
    weights = WEIGHTS[a.model]
    record = {
        "model": a.model,
        "local_attn_window": WINDOWS[a.model],
        "checkpoint": str(weights),
        "source_data": str(a.data.resolve()),
        "input_size": a.size,
        "source_size": list(np.asarray(demos[0]["images"]).shape[1:3]),
        "batch_size": a.batch_size,
        "extraction_precision": a.precision,
        "wavelet_impl": os.environ.get("MOBILEMAMBA_WAVELET_IMPL", "orig"),
        "bidi_use_flip": os.environ.get("MOBILEMAMBA_BIDI_USE_FLIP", "0"),
        "feature_shape": list(shape),
        "feature_dtype": "float16",
        "normalization": "ImageNet mean/std",
        "interpolation": "bilinear antialias",
        "demo_lengths": lens,
        "actions_shape": [total, 4],
        "proprio_shape": [total, 4],
    }
    meta.write_text(json.dumps(record, indent=2) + "\n")
    print("FEATURES_READY " + json.dumps(record, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
