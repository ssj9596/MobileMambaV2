#!/usr/bin/env python3
"""Evaluate a trained spatial BC policy in CortexBench's Meta-World tasks."""

import argparse
import json
import os
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from downstream.policy import SpatialPolicy

from .encoder import WINDOWS, SpatialEncoder
from .prepare import preprocess


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument(
        "--task",
        choices=[
            "bin-picking",
            "assembly",
            "button-press-topdown",
            "drawer-open",
            "hammer",
        ],
        required=True,
    )
    p.add_argument("--episodes", type=int, default=25)
    p.add_argument("--horizon", type=int, default=500)
    p.add_argument("--seed", type=int, default=54321)
    p.add_argument("--render-size", type=int, default=256)
    p.add_argument("--camera", default="top_cap2")
    p.add_argument("--render-gpu-id", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if min(a.episodes, a.horizon, a.render_size) < 1:
        raise ValueError("Invalid evaluation settings")
    if a.out.exists():
        raise FileExistsError(f"Refusing to overwrite {a.out}")
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    os.environ.setdefault("MOBILEMAMBA_BIDI_USE_FLIP", cfg.get("bidi_use_flip", "0"))
    device = torch.device(a.device)
    if cfg.get("local_attn_window") != WINDOWS[cfg["model"]]:
        raise RuntimeError("Backbone attention windows differ from feature extraction")
    if cfg["model"] in ("l1_sup_w866", "l1_dino_w866") and (
        os.environ.get("MOBILEMAMBA_WAVELET_IMPL", "orig")
        != cfg.get("wavelet_impl", "orig")
        or os.environ.get("MOBILEMAMBA_BIDI_USE_FLIP", "0")
        != cfg.get("bidi_use_flip", "0")
    ):
        raise RuntimeError("V2 inference settings differ from feature extraction")
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    from metaworld.envs import ALL_V2_ENVIRONMENTS_GOAL_OBSERVABLE

    envname = f"{a.task}-v2-goal-observable"
    env = ALL_V2_ENVIRONMENTS_GOAL_OBSERVABLE[envname]()
    env._freeze_rand_vec = False
    encoder = SpatialEncoder(cfg["model"], device)
    policy = SpatialPolicy(
        ckpt["policy"]["neck.0.weight"].shape[1] // cfg["history"], cfg["history"]
    ).to(device)
    policy.load_state_dict(ckpt["policy"], strict=True)
    policy.eval()
    episodes = []
    start = time.perf_counter()
    with torch.inference_mode():
        for i in range(a.episodes):
            episode_seed = a.seed + i
            env.seed(episode_seed)
            np.random.seed(episode_seed)
            env.reset()
            history = deque(maxlen=cfg["history"])
            success = False
            ever_success = False
            ret = 0.0
            steps = 0
            for t in range(a.horizon):
                rgb = env.sim.render(
                    width=a.render_size,
                    height=a.render_size,
                    depth=False,
                    camera_name=a.camera,
                    device_id=a.render_gpu_id,
                )[::-1, :, :].copy()
                x = preprocess(rgb[None], cfg["input_size"], device)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=(
                        cfg.get("extraction_precision", "bf16") == "bf16"
                        and device.type == "cuda"
                    ),
                ):
                    feature = encoder(x)
                # Match the on-disk float16 feature cache used during policy training.
                feature = feature.to(torch.float16).float().squeeze(0)
                if not history:
                    for _ in range(cfg["history"]):
                        history.append(feature)
                else:
                    history.append(feature)
                hist = torch.stack(list(history), dim=0).unsqueeze(0)
                proprio = torch.as_tensor(
                    env._get_obs()[:4].copy(), dtype=torch.float32, device=device
                ).unsqueeze(0)
                action = policy(hist, proprio).squeeze(0).cpu().numpy()
                if not np.isfinite(action).all():
                    raise RuntimeError(f"Nonfinite action in episode {i}, step {t}")
                obs, reward, done, info = env.step(action)
                ret += float(reward)
                steps = t + 1
                success = bool(info.get("success", False))
                ever_success = ever_success or success
                if done:
                    break
            record = {
                "episode": i,
                "seed": episode_seed,
                "success": success,
                "ever_success": ever_success,
                "steps": steps,
                "reward": ret,
            }
            episodes.append(record)
            print(json.dumps(record), flush=True)
    env.close()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "local_attn_window": cfg["local_attn_window"],
        "task": a.task,
        "environment": envname,
        "model": cfg["model"],
        "checkpoint": str(a.checkpoint.resolve()),
        "checkpoint_epoch": ckpt["epoch"],
        "eval_seed_base": a.seed,
        "episodes": a.episodes,
        "horizon": a.horizon,
        "camera": a.camera,
        "render_size": a.render_size,
        "backbone_input_size": cfg["input_size"],
        "history": cfg["history"],
        "success_definition": "last-step success, matching CortexBench Meta-World",
        "success_rate": sum(x["success"] for x in episodes) / len(episodes),
        "ever_success_rate": sum(x["ever_success"] for x in episodes) / len(episodes),
        "seconds": time.perf_counter() - start,
        "episode_results": episodes,
    }
    temp = a.out.with_suffix(a.out.suffix + ".part")
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace(a.out)
    print(
        "EVALUATION_COMPLETE "
        + json.dumps(
            {
                "success_rate": result["success_rate"],
                "ever_success_rate": result["ever_success_rate"],
                "episodes": len(episodes),
                "output": str(a.out),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
