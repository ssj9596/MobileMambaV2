"""Spatial behavior-cloning head used with the frozen L1 backbones."""
import torch
from torch import nn
from torch.nn import functional as F


class SpatialPolicy(nn.Module):
    def __init__(self, channels=608, history=3, proprio_dim=4, action_dim=4):
        super().__init__()
        self.channels = channels
        self.history = history
        self.neck = nn.Sequential(
            nn.Conv2d(channels * history, 256, 4, stride=2, padding=1),
            nn.LayerNorm([256, 7, 7]), nn.ReLU(),
            nn.Conv2d(256, 256, 3, stride=2),
            nn.LayerNorm([256, 3, 3]), nn.ReLU(),
            nn.Conv2d(256, 256, 3), nn.LayerNorm([256, 1, 1]),
            nn.ReLU(), nn.Flatten(),
        )
        self.input_bn = nn.BatchNorm1d(256 + proprio_dim)
        self.fc1 = nn.Linear(256 + proprio_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 256)
        self.output = nn.Linear(256, action_dim)
        with torch.no_grad():
            self.output.weight.mul_(0.01)
            self.output.bias.mul_(0.01)

    def forward(self, history_features, proprio):
        batch, history, channels, h, w = history_features.shape
        if (history, channels) != (self.history, self.channels):
            raise ValueError("The history length or feature width differs from the policy configuration.")
        features = history_features.reshape(batch * history, channels, h, w).float()
        features = F.interpolate(features, size=(14, 14), mode="bilinear", align_corners=False)
        features = self.neck(features.reshape(batch, history * channels, 14, 14))
        hidden = self.input_bn(torch.cat((features, proprio.float()), dim=1))
        hidden = F.relu(self.fc1(hidden))
        hidden = F.relu(self.fc2(hidden))
        return self.output(F.relu(self.fc3(hidden)))
