"""Load an ImageNet-1K DINOv3-distilled MobileMambaV2 feature extractor."""

from argparse import Namespace
from importlib import import_module
from pathlib import Path

import torch

from model import get_model


def build_backbone(scale, *, windows=(8, 8, 8)):
    """Build a randomly initialized feature extractor and return its channel count."""
    configs = {"B": "b4", "L1": "l1", "L2": "l2", "L3": "l3"}
    recipe = import_module("configs.mobilemambav2." + configs[scale])
    cfg = Namespace(**vars(recipe.model))
    cfg.model_kwargs = dict(cfg.model_kwargs, num_classes=0, local_attn_window=windows)
    return get_model(cfg), cfg.model_kwargs["embed_dim"][-1]


def load_backbone(scale, weights=None, device="cpu", *, windows=(8, 8, 8)):
    """Load a frozen backbone with a globally pooled image feature."""
    backbone, _ = build_backbone(scale, windows=windows)
    path = (
        Path(weights)
        if weights is not None
        else Path(__file__).resolve().parents[1] / "weights" / "distillation" / scale / f"mobilemambav2_{scale.lower()}_dinov3.pth"
    )
    state = torch.load(path, map_location="cpu", weights_only=True)
    backbone.load_state_dict(state, strict=True)
    return backbone.requires_grad_(False).eval().to(device)
