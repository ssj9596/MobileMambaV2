"""HuggingFace DINOv3 ViT/16 -> LightlyTrain adapter."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor
from torch.nn import Module


class HFDINOv3ViTWrapper(Module):
    """Adapt ``transformers.DINOv3ViTModel`` to Lightly's v3 protocol.

    The HuggingFace sequence is ``[CLS, registers, patch tokens]``.  Lightly
    expects only patch tokens as an NCHW feature map and uses the CLS token for
    the pooled/global representation.  DINOv3's final model norm has already
    been applied by ``DINOv3ViTModel.forward``; no additional normalization is
    inserted here.
    """

    def __init__(
        self,
        model: Module,
        *,
        patch_size: int | None = None,
        num_register_tokens: int | None = None,
        force_float32: bool = False,
        output_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        config: Any = getattr(model, "config", None)
        model_type = getattr(config, "model_type", None)
        if model_type not in (None, "dinov3_vit"):
            raise TypeError(f"Expected a DINOv3 ViT model, got model_type={model_type!r}")
        self._model = model
        self._feature_dim = int(
            getattr(config, "hidden_size", getattr(model, "hidden_size", 0))
        )
        if self._feature_dim <= 0:
            raise ValueError("Could not determine the DINOv3 hidden size")
        self._patch_size = int(
            patch_size if patch_size is not None else getattr(config, "patch_size", 16)
        )
        self._num_register_tokens = int(
            num_register_tokens
            if num_register_tokens is not None
            else getattr(config, "num_register_tokens", 0)
        )
        if self._patch_size <= 0 or self._num_register_tokens < 0:
            raise ValueError(
                f"Invalid DINOv3 layout: patch_size={self._patch_size}, "
                f"num_register_tokens={self._num_register_tokens}"
            )
        self._force_float32 = bool(force_float32)
        self._output_dtype = output_dtype

    @classmethod
    def from_pretrained(
        cls,
        path: str | Path,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype = torch.bfloat16,
        force_float32: bool = False,
    ) -> "HFDINOv3ViTWrapper":
        """Load a local HF checkpoint without network access."""

        from transformers import AutoModel

        path = Path(path).expanduser()
        if not (path / "config.json").is_file():
            raise FileNotFoundError(f"HF teacher directory has no config.json: {path}")
        load_dtype = torch.float32 if force_float32 else dtype
        # ``dtype`` is the current Transformers spelling.  Keep a fallback for
        # older versions used by some Lightly environments.
        try:
            model = AutoModel.from_pretrained(
                str(path), local_files_only=True, dtype=load_dtype
            )
        except TypeError:
            model = AutoModel.from_pretrained(
                str(path), local_files_only=True, torch_dtype=load_dtype
            )
        if device is not None:
            model = model.to(device=device)
        model.eval()
        model.requires_grad_(False)
        return cls(
            model=model,
            force_float32=force_float32,
            output_dtype=load_dtype,
        )

    def feature_dim(self) -> int:
        return self._feature_dim

    def patch_size(self) -> int:
        return self._patch_size

    def forward_features(self, x: Tensor) -> dict[str, Tensor]:
        if x.ndim != 4:
            raise ValueError(f"Expected NCHW input, got shape {tuple(x.shape)}")
        _, _, height, width = x.shape
        if height % self._patch_size or width % self._patch_size:
            raise ValueError(
                "DINOv3 ViT requires input dimensions divisible by its patch size; "
                f"got {(height, width)}"
            )
        patch_h = height // self._patch_size
        patch_w = width // self._patch_size

        # BF16 is the normal path.  On the current A800 stack it requires
        # TORCH_BLAS_PREFER_CUBLASLT=1, which the project runner sets before
        # importing torch.  ``force_float32`` remains available only as a
        # diagnostic fallback.
        if self._force_float32 and x.device.type in {"cuda", "cpu"}:
            autocast = torch.autocast(device_type=x.device.type, enabled=False)
        else:
            autocast = nullcontext()
        with autocast:
            model_input = x.float() if self._force_float32 else x
            output = self._model(pixel_values=model_input)

        sequence = _get_output_field(output, "last_hidden_state")
        if not self._force_float32 and self._output_dtype is not None:
            # Some Transformer LayerNorm kernels return FP32 under an outer
            # autocast context even when the checkpoint is BF16.  Keep the
            # teacher feature contract explicitly BF16 for the v3 loss.
            sequence = sequence.to(self._output_dtype)
        expected_patches = patch_h * patch_w
        prefix = 1 + self._num_register_tokens
        expected_length = prefix + expected_patches
        if sequence.ndim != 3 or sequence.shape[1] != expected_length:
            raise RuntimeError(
                "Unexpected HF DINOv3 sequence shape: "
                f"got {tuple(sequence.shape)}, expected [B,{expected_length},D] "
                f"for input {(height, width)}"
            )
        cls_token = sequence[:, 0]
        patch_tokens = sequence[:, prefix:]
        features = patch_tokens.transpose(1, 2).reshape(
            sequence.shape[0], sequence.shape[2], patch_h, patch_w
        )
        return {"features": features, "cls_token": cls_token}

    def forward_pool(self, x: Mapping[str, Tensor]) -> dict[str, Tensor]:
        if "cls_token" not in x:
            raise KeyError("DINOv3 forward_pool expects the CLS token")
        return {"pooled_features": x["cls_token"][..., None, None]}

    def get_model(self) -> Module:
        return self._model

    def architecture_info(self) -> dict[str, str]:
        return {"model_type": "transformer", "norm_type": "layernorm"}

    def make_teacher(self) -> None:
        """Compatibility hook used by Lightly's native DINO wrappers."""

    def forward(self, x: Tensor) -> Tensor:
        features = self.forward_features(x)
        return self.forward_pool(features)["pooled_features"]


def _get_output_field(output: Any, name: str) -> Tensor:
    if isinstance(output, Mapping):
        value = output.get(name)
    else:
        value = getattr(output, name, None)
    if not isinstance(value, Tensor):
        raise RuntimeError(f"HF DINOv3 output has no tensor field {name!r}")
    return value
