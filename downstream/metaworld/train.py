#!/usr/bin/env python3
"""Train a frozen-feature behavior-cloning policy; rollout evaluation is separate."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from downstream.policy import SpatialPolicy


class CachedTrajectories(Dataset):
    def __init__(self, folder, history):
        self.meta = json.loads((folder / "metadata.json").read_text())
        self.shape = tuple(self.meta["feature_shape"])
        self.history = history
        expected = int(np.prod(self.shape)) * np.dtype(np.float16).itemsize
        if (folder / "features.f16").stat().st_size != expected:
            raise RuntimeError("Feature cache size mismatch")
        self.features = np.memmap(
            folder / "features.f16", mode="r", dtype=np.float16, shape=self.shape
        )
        with np.load(folder / "trajectory_arrays.npz") as d:
            self.actions = d["actions"]
            self.proprio = d["proprio"]
            self.lengths = d["lengths"]
        if (
            sum(self.lengths) != self.shape[0]
            or self.actions.shape != (self.shape[0], 4)
            or self.proprio.shape != (self.shape[0], 4)
        ):
            raise RuntimeError("Trajectory metadata mismatch")
        self.bounds = np.r_[0, np.cumsum(self.lengths)]

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, index):
        start = int(self.bounds[np.searchsorted(self.bounds[1:], index, side="right")])
        ids = [max(start, index - k) for k in range(self.history - 1, -1, -1)]
        return (
            torch.from_numpy(np.array(self.features[ids], copy=True)),
            torch.from_numpy(self.proprio[index]),
            torch.from_numpy(self.actions[index]),
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=5)
    p.add_argument("--history", type=int, default=3)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    if (
        min(a.epochs, a.batch_size, a.history, a.save_every) < 1
        or a.lr <= 0
        or a.batch_size < 2
        or (a.max_steps is not None and a.max_steps < 1)
    ):
        raise ValueError("Invalid training arguments")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if (a.out_dir / "train.jsonl").exists():
        raise FileExistsError("Output already exists; use a new directory")
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    d = CachedTrajectories(a.cache, a.history)
    device = torch.device(a.device)
    model = SpatialPolicy(d.shape[1], a.history).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    g = torch.Generator().manual_seed(a.seed)
    loader = DataLoader(
        d,
        batch_size=a.batch_size,
        shuffle=True,
        num_workers=0,
        generator=g,
        drop_last=(len(d) % a.batch_size == 1),
    )
    if len(d) < 2 or not len(loader):
        raise ValueError("No batch suitable for BatchNorm")
    cfg = {
        "model": d.meta["model"],
        "local_attn_window": d.meta["local_attn_window"],
        "cache": str(a.cache.resolve()),
        "feature_shape": list(d.shape),
        "pretraining_checkpoint": d.meta["checkpoint"],
        "input_size": d.meta["input_size"],
        "extraction_precision": d.meta["extraction_precision"],
        "wavelet_impl": d.meta.get("wavelet_impl", "orig"),
        "bidi_use_flip": d.meta.get("bidi_use_flip", "0"),
        "history": a.history,
        "epochs": a.epochs,
        "batch_size": a.batch_size,
        "learning_rate": a.lr,
        "seed": a.seed,
        "feature_adaptation": "bilinear 14x14 before Theia-style neck",
        "device": str(device),
        "dataset_frames": len(d),
        "demo_lengths": d.lengths.tolist(),
    }
    (a.out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    step = 0
    with (a.out_dir / "train.jsonl").open("a", buffering=1) as log:
        for epoch in range(1, a.epochs + 1):
            model.train()
            total = 0.0
            count = 0
            start = time.perf_counter()
            for features, proprio, actions in loader:
                features = features.to(device)
                proprio = proprio.to(device)
                actions = actions.to(device)
                opt.zero_grad(set_to_none=True)
                pred = model(features, proprio)
                loss = torch.nn.functional.mse_loss(pred, actions)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss epoch {epoch}")
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(actions)
                count += len(actions)
                step += 1
                if step == a.max_steps:
                    if not all(torch.isfinite(p).all() for p in model.parameters()):
                        raise FloatingPointError("Nonfinite policy parameters")
                    checkpoint = a.out_dir / f"step_{step:06d}.pt"
                    torch.save(
                        {
                            "policy": model.state_dict(),
                            "optimizer": opt.state_dict(),
                            "epoch": epoch,
                            "step": step,
                            "config": cfg,
                        },
                        checkpoint,
                    )
                    row = {
                        "epoch": epoch,
                        "step": step,
                        "mse": float(loss.detach()),
                        "frames": count,
                    }
                    log.write(json.dumps(row) + "\n")
                    print(json.dumps(row), flush=True)
                    return
            row = {
                "epoch": epoch,
                "mse": total / count,
                "frames": count,
                "seconds": time.perf_counter() - start,
            }
            log.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            if epoch % a.save_every == 0 or epoch == a.epochs:
                torch.save(
                    {
                        "policy": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "epoch": epoch,
                        "config": cfg,
                    },
                    a.out_dir / f"epoch_{epoch:03d}.pt",
                )
    print("POLICY_TRAINING_COMPLETE (offline only)", flush=True)


if __name__ == "__main__":
    main()
