"""Frozen L1 spatial encoders used for Meta-World feature extraction and rollouts."""

from pathlib import Path

import torch
from configs.mobilemambav2.l1 import model as supervised_config
from distillation.load_backbone import load_backbone
from model import get_model

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = {
    "l1_sup_w866": ROOT / "weights/classification/L1/mobilemambav2_l1.pth",
    "l1_dino_w866": ROOT / "weights/distillation/L1/mobilemambav2_l1_dinov3.pth",
}
WINDOWS = {name: [8, 6, 6] for name in WEIGHTS}


class SpatialEncoder(torch.nn.Module):
    def __init__(self, name, device):
        super().__init__()
        if name == "l1_dino_w866":
            self.model = load_backbone("L1", device=device, windows=WINDOWS[name])
        elif name == "l1_sup_w866":
            self.model = get_model(supervised_config)
            self.model.load_state_dict(
                torch.load(WEIGHTS[name], map_location="cpu", weights_only=True)
            )
            self.model.to(device).requires_grad_(False).eval()
        else:
            raise ValueError(f"Unknown encoder: {name}")

    def forward(self, images):
        return self.model.forward_features(images)
