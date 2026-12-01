"""Train a MobileMambaV2 student against a frozen DINOv3 ViT-L/16 teacher."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("TORCH_BLAS_PREFER_CUBLASLT", "1")

import torch
from lightly_train._commands import train_helpers
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader

from .lmdb import MobileMambaImageFolderLMDB
from .load_backbone import build_backbone
from .multires import (
    MultiResolutionDistillationV3,
    MultiResolutionDistillationV3Transform,
    MultiResolutionDistillationV3TransformArgs,
    ResolutionBatchSampler,
    ResolutionBatchSamplerEpochCallback,
)
from .student import MobileMambaLightlyWrapper
from .teacher import HFDINOv3ViTWrapper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["B", "L1", "L2", "L3"], required=True)
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="ImageNet training LMDB or its parent directory",
    )
    parser.add_argument(
        "--teacher",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "pretrained/dinov3-vitl16-pretrain-lvd1689m",
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--epochs", default=300, type=int)
    parser.add_argument(
        "--batch-size",
        default=1024,
        type=int,
        help="Global batch across all nodes and GPUs",
    )
    parser.add_argument("--devices", default=8, type=int, help="GPUs per node")
    parser.add_argument("--nodes", default=1, type=int)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument(
        "--resume", type=Path, help="Lightning checkpoint from an interrupted run"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    world_size = args.nodes * args.devices
    if (
        min(args.nodes, args.devices, args.epochs, args.batch_size) < 1
        or args.workers < 0
        or args.max_steps == 0
        or args.max_steps < -1
    ):
        parser.error("Invalid topology, epoch, batch, worker or step count.")
    if args.batch_size % world_size or args.batch_size // world_size < 2:
        parser.error(
            "Global batch must divide evenly across GPUs with at least two images per GPU."
        )
    if (args.out / "backbone.pt").exists() and args.resume is None:
        parser.error("Choose a fresh output directory or specify --resume.")
    seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("high")
    transform_args = MultiResolutionDistillationV3TransformArgs()
    transform_args.resolve_auto()
    dataset = MobileMambaImageFolderLMDB(
        args.data,
        split="train",
        transform=MultiResolutionDistillationV3Transform(transform_args),
    )
    sampler = ResolutionBatchSampler(
        dataset_size=len(dataset), global_batch_size=args.batch_size, seed=args.seed
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        pin_memory=True,
    )
    backbone, channels = build_backbone(args.model)
    student = MobileMambaLightlyWrapper(backbone, channels)
    teacher = HFDINOv3ViTWrapper.from_pretrained(args.teacher)
    method_cls = MultiResolutionDistillationV3
    optimizer = train_helpers.get_optimizer_args("auto", None, method_cls, student)
    method_args = train_helpers.get_method_args(
        method_cls,
        {"teacher": teacher},
        train_helpers.get_scaling_info(len(dataset), args.epochs),
        optimizer,
        student,
    )
    method = train_helpers.get_method(
        method_cls,
        method_args,
        optimizer,
        train_helpers.get_embedding_model(student),
        args.batch_size,
        3,
    )
    output = args.out.resolve()
    trainer = Trainer(
        default_root_dir=output,
        accelerator="gpu",
        devices=args.devices,
        num_nodes=args.nodes,
        strategy="ddp" if world_size > 1 else "auto",
        sync_batchnorm=world_size > 1,
        max_epochs=args.epochs,
        max_steps=args.max_steps,
        precision="bf16-mixed",
        use_distributed_sampler=False,
        logger=CSVLogger(str(output), name="metrics"),
        log_every_n_steps=1 if args.max_steps > 0 else 50,
        callbacks=[
            ResolutionBatchSamplerEpochCallback(),
            ModelCheckpoint(
                dirpath=output / "checkpoints", save_last=True, save_top_k=0
            ),
        ],
        enable_model_summary=False,
    )
    trainer.fit(method, loader, ckpt_path=args.resume)
    if trainer.is_global_zero:
        loss = float(trainer.callback_metrics["train_loss"])
        if not torch.isfinite(torch.tensor(loss)):
            raise FloatingPointError(f"Nonfinite final loss: {loss}")
        tmp = output / "backbone.pt.part"
        torch.save(backbone.state_dict(), tmp)
        tmp.replace(output / "backbone.pt")
        print(
            f"optimizer_steps={trainer.global_step} loss={loss:.6f} backbone={output / 'backbone.pt'}",
            flush=True,
        )


if __name__ == "__main__":
    main()
