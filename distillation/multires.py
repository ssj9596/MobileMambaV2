"""Batch-homogeneous 256/512 extension for Lightly DistillationV3.

Lightly's stock ``random_resize`` changes the crop scale but keeps one fixed
output size.  This module adds a deliberately small extension for MobileMamba:
the sampler chooses one resolution for a whole batch, and the transform emits
the ordinary *single* DistillationV3 view at that resolution.  Consequently
DistillationV3 computes both its pooled (global) and spatial (local) losses on
the same-resolution input.  A 2:1 ``256:512`` batch schedule is supported.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import torch
from pydantic import Field
from pytorch_lightning import Callback, LightningModule, Trainer
from torch.utils.data import Sampler

from lightly_train._methods.distillationv3.distillationv3 import DistillationV3
from lightly_train._methods.distillationv3.distillationv3_transform import (
    DistillationV3TransformArgs,
)
from lightly_train._transforms.transform import (
    MethodTransform,
    RandomResizeArgs,
    RandomResizedCropArgs,
)
from lightly_train._transforms.view_transform import ViewTransform, ViewTransformArgs
from lightly_train.types import ImageSizeTuple, TransformInput, TransformOutput




class MultiResolutionDistillationV3TransformArgs(DistillationV3TransformArgs):
    """Transform settings shared by the supported batch resolutions."""

    # ``image_size`` remains the largest/default size for Lightly's config and
    # normalization validation.  ``resolution_sizes`` controls the dispatcher
    # used by the LMDB dataset when a sampler supplies ``_resolution``.
    image_size: ImageSizeTuple = (512, 512)
    resolution_sizes: tuple[int, ...] = (256, 512)
    resolution_ratio: tuple[int, ...] = (2, 1)
    random_resize: RandomResizeArgs | None = Field(
        default_factory=lambda: RandomResizeArgs(min_scale=0.14, max_scale=1.0)
    )


def _make_view_transform(
    args: MultiResolutionDistillationV3TransformArgs, size: int
) -> ViewTransform:
    return ViewTransform(
        ViewTransformArgs(
            channel_drop=args.channel_drop,
            random_resized_crop=RandomResizedCropArgs(
                size=(int(size), int(size)), scale=args.random_resize
            ),
            random_flip=args.random_flip,
            random_rotation=args.random_rotation,
            color_jitter=args.color_jitter,
            random_gray_scale=args.random_gray_scale,
            gaussian_blur=args.gaussian_blur,
            solarize=args.solarize,
            normalize=args.normalize,
        )
    )


class MultiResolutionDistillationV3Transform(MethodTransform):
    """Dispatch one ordinary DistillationV3 view by batch-sampler resolution.

    The dataset adds ``_resolution`` to the transform input.  For callers that
    use the transform directly, the largest configured resolution is used.
    Only one view is returned: the upstream DistillationV3 method then feeds
    that same view to both its global and local loss branches.
    """

    def __init__(self, transform_args: MultiResolutionDistillationV3TransformArgs):
        super().__init__(transform_args=transform_args)
        sizes = tuple(int(size) for size in transform_args.resolution_sizes)
        if not sizes or any(size <= 0 or size % 16 for size in sizes):
            raise ValueError("resolution_sizes must contain positive multiples of 16")
        if len(transform_args.resolution_ratio) != len(sizes):
            raise ValueError("resolution_ratio must match resolution_sizes")
        if any(int(weight) <= 0 for weight in transform_args.resolution_ratio):
            raise ValueError("resolution_ratio values must be positive")
        self.resolution_sizes = sizes
        self.transforms = {
            size: _make_view_transform(transform_args, size) for size in sizes
        }

    def __call__(self, input: TransformInput) -> TransformOutput:
        # ``TypedDict`` intentionally does not expose this project-local key;
        # use a runtime lookup so ordinary Lightly transforms remain compatible.
        requested = input.get("_resolution")  # type: ignore[typeddict-item]
        size = int(requested) if requested is not None else max(self.resolution_sizes)
        try:
            transform = self.transforms[size]
        except KeyError as exc:
            raise ValueError(
                f"Unsupported batch resolution {size}; expected {self.resolution_sizes}"
            ) from exc
        # Do not forward the dispatcher-only key to Albumentations.  Current
        # Albumentations accepts unknown keys in non-strict mode, but older
        # releases reject them; stripping it keeps this extension version
        # independent and prevents metadata leakage into the returned view.
        transform_input = dict(input)
        transform_input.pop("_resolution", None)
        return [transform(transform_input)]  # type: ignore[arg-type]

    @staticmethod
    def transform_args_cls() -> type[MultiResolutionDistillationV3TransformArgs]:
        return MultiResolutionDistillationV3TransformArgs


class MultiResolutionDistillationV3(DistillationV3):
    """Stock DistillationV3 loss with a batch-level resolution dispatcher."""

    @staticmethod
    def transform_cls() -> type[MethodTransform]:
        return MultiResolutionDistillationV3Transform


class ResolutionBatchSampler(Sampler[list[tuple[int, int]]]):
    """Yield distributed, batch-homogeneous resolution batches.

    ``resolution_ratio=(2,1)`` yields two 256 batches for every 512 batch.  A
    fresh source permutation is generated on every iterator, while all ranks
    derive the same global batches and take disjoint contiguous local shards.
    The rank/world-size are read lazily so Lightning DDP child processes see
    their final environment even though the DataLoader is built beforehand.
    """

    def __init__(
        self,
        *,
        dataset_size: int,
        global_batch_size: int,
        resolution_sizes: Sequence[int] = (256, 512),
        resolution_ratio: Sequence[int] = (2, 1),
        seed: int = 0,
    ) -> None:
        if dataset_size <= 0 or global_batch_size <= 0:
            raise ValueError("dataset_size and global_batch_size must be positive")
        sizes = tuple(int(size) for size in resolution_sizes)
        ratio = tuple(int(weight) for weight in resolution_ratio)
        if len(sizes) != len(ratio) or not sizes:
            raise ValueError(
                "resolution_sizes and resolution_ratio must have equal length"
            )
        if any(size <= 0 or size % 16 for size in sizes):
            raise ValueError("all resolutions must be positive multiples of 16")
        if any(weight <= 0 for weight in ratio):
            raise ValueError("all resolution weights must be positive")
        self.dataset_size = int(dataset_size)
        self.global_batch_size = int(global_batch_size)
        self.resolution_sizes = sizes
        self.resolution_ratio = ratio
        self.seed = int(seed)
        self.epoch = 0
        self.num_global_batches = self.dataset_size // self.global_batch_size
        if self.num_global_batches < 1:
            raise ValueError("dataset is smaller than one global batch")
        pattern: list[int] = []
        for size, weight in zip(sizes, ratio):
            pattern.extend([size] * weight)
        self._pattern = tuple(pattern)

    def _distributed_context(self) -> tuple[int, int]:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank(), torch.distributed.get_world_size()
        world = int(os.environ.get("WORLD_SIZE", "1"))
        rank = int(os.environ.get("RANK", "0"))
        if world <= 0 or rank < 0 or rank >= world:
            raise ValueError(f"invalid distributed context rank={rank}, world={world}")
        return rank, world

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        rank, world = self._distributed_context()
        if self.global_batch_size % world:
            raise ValueError(
                f"global batch {self.global_batch_size} is not divisible by "
                f"world size {world}"
            )
        local_batch_size = self.global_batch_size // world
        rng = np.random.default_rng(self.seed + self.epoch)
        permutation = rng.permutation(self.dataset_size)
        offset = (self.epoch * 1) % len(self._pattern)
        for batch_index in range(self.num_global_batches):
            start = batch_index * self.global_batch_size
            global_indices = permutation[start : start + self.global_batch_size]
            resolution = self._pattern[(batch_index + offset) % len(self._pattern)]
            local_start = rank * local_batch_size
            local_indices = global_indices[local_start : local_start + local_batch_size]
            yield [(int(index), int(resolution)) for index in local_indices]
        self.epoch += 1

    def __len__(self) -> int:
        return self.num_global_batches

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)


class ResolutionBatchSamplerEpochCallback(Callback):
    """Synchronize a resolution sampler with Lightning's epoch counter.

    PyTorch's standard ``DistributedSampler`` is normally responsible for
    receiving ``set_epoch`` calls from Lightning.  The project sampler is
    deliberately used with ``use_distributed_sampler=False`` because it shards
    each global batch itself, so Lightning otherwise has no way to restore the
    sampler's epoch when a run is resumed.  This tiny runtime-only callback
    makes a resumed run start its 256/512 schedule at the actual
    ``trainer.current_epoch``.  It also handles a partially consumed iterator
    (for example ``limit_train_batches`` in a smoke test) without relying on
    the generator reaching its final ``self.epoch += 1`` statement.
    """

    @staticmethod
    def _set_epoch(loader: Any, epoch: int) -> bool:
        """Recursively find project batch samplers in Lightning loader forms."""

        if loader is None:
            return False
        sampler = getattr(loader, "batch_sampler", None)
        if isinstance(sampler, ResolutionBatchSampler):
            sampler.set_epoch(epoch)
            return True
        if isinstance(loader, Mapping):
            found = False
            for value in loader.values():
                found = (
                    ResolutionBatchSamplerEpochCallback._set_epoch(value, epoch)
                    or found
                )
            return found
        if isinstance(loader, (list, tuple)):
            found = False
            for value in loader:
                found = (
                    ResolutionBatchSamplerEpochCallback._set_epoch(value, epoch)
                    or found
                )
            return found
        # Lightning's CombinedLoader exposes the underlying iterable through
        # ``iterables`` in some releases.
        iterables = getattr(loader, "iterables", None)
        if iterables is not None and iterables is not loader:
            return ResolutionBatchSamplerEpochCallback._set_epoch(iterables, epoch)
        return False

    def on_train_epoch_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        del pl_module
        self._set_epoch(trainer.train_dataloader, int(trainer.current_epoch))
