from typing import Mapping
from torch import Tensor
from torch.nn import AdaptiveAvgPool2d, Module


class MobileMambaLightlyWrapper(Module):
    """Expose a MobileMamba backbone through LightlyTrain's model protocol.

    ``forward_features`` intentionally returns the *raw* final stage map.  The
    Lightly v3 method owns the two 608->teacher-dimension projection heads and
    the L2 normalization, so adding a DINO-specific LayerNorm here would change
    the method's objective.
    """

    def __init__(self, model: Module, feature_dim: int = 608) -> None:
        super().__init__()
        required = ("patch_embed", "blocks1", "blocks2", "blocks3")
        missing = [name for name in required if not hasattr(model, name)]
        if missing:
            raise TypeError(
                "MobileMamba model is missing feature stages: " + ", ".join(missing)
            )
        self._model = model
        self._pool = AdaptiveAvgPool2d((1, 1))
        self._feature_dim = int(feature_dim)

    def forward_features(self, x: Tensor) -> dict[str, Tensor]:
        if x.ndim != 4:
            raise ValueError(f"Expected NCHW input, got shape {tuple(x.shape)}")
        x = self._model.patch_embed(x)
        x = self._model.blocks1(x)
        x = self._model.blocks2(x)
        x = self._model.blocks3(x)
        if x.ndim != 4 or x.shape[1] != self._feature_dim:
            raise RuntimeError(
                "Unexpected MobileMamba feature shape: "
                f"got {tuple(x.shape)}, expected channel dimension {self._feature_dim}"
            )
        return {"features": x}

    def forward_pool(self, x: Mapping[str, Tensor]) -> dict[str, Tensor]:
        if "features" not in x:
            raise KeyError("forward_pool expects the output of forward_features")
        return {"pooled_features": self._pool(x["features"])}

    def feature_dim(self) -> int:
        return self._feature_dim

    def get_model(self) -> Module:
        return self._model

    def architecture_info(self) -> dict[str, str]:
        # MobileMamba combines convolution, Mamba and local attention blocks.
        # ``hybrid`` selects Lightly's default transformer-style AdamW recipe
        # (including automatic weight_decay=0.04 for DistillationV3).
        return {"model_type": "hybrid", "norm_type": "batchnorm"}

    def forward(self, x: Tensor) -> Tensor:
        """Convenience forward returning a pooled feature map."""

        features = self.forward_features(x)
        return self.forward_pool(features)["pooled_features"]
