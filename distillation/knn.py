"""Evaluate a released or newly distilled backbone using weighted ImageNet k-NN."""

import argparse
from argparse import Namespace
import json
from pathlib import Path
from typing import Any, Sequence
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from data.lmdb_dataset import ImageFolderLMDB
from .load_backbone import load_backbone


def build_eval_transform(image_size: int = 384, resize_size: int | None = None) -> Any:
    """Build a deterministic ImageNet evaluation transform.

    The default resize follows the DINOv3 256/224 ratio, scaled to the
    requested crop size (439 -> 384 for this experiment).  Supplying
    ``resize_size=image_size`` gives a direct square resize/crop.
    """

    if image_size <= 0:
        raise ValueError("image_size must be positive")
    if resize_size is None:
        resize_size = int(round(image_size * 256 / 224))
    if resize_size < image_size:
        raise ValueError("resize_size must be >= image_size")
    return transforms.Compose(
        [
            transforms.Resize(
                resize_size, interpolation=transforms.InterpolationMode.BICUBIC
            ),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )


def _choose_bank_device(
    requested: str,
    *,
    device: torch.device,
    n_features: int,
    feature_dim: int,
) -> torch.device:
    requested = requested.lower()
    if requested == "cpu":
        return torch.device("cpu")
    if requested in {"cuda", "gpu"}:
        if device.type != "cuda":
            raise ValueError("--bank-device cuda requires a CUDA compute device")
        return device
    if requested != "auto":
        raise ValueError(f"Unknown bank device: {requested}")
    if device.type != "cuda":
        return torch.device("cpu")
    required = n_features * feature_dim * 4
    try:
        free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
    except Exception:
        free_bytes = 0
    # Keep at least 25% of currently free memory for the model and GEMM
    # workspace.  The evaluator still works in CPU-streaming mode when this
    # estimate says the whole bank is too large.
    return device if required < int(free_bytes * 0.70) else torch.device("cpu")


@torch.inference_mode()
def weighted_knn(
    train_features: Tensor,
    train_labels: Tensor,
    query_features: Tensor,
    query_labels: Tensor,
    *,
    ks: Sequence[int] = (10, 20, 100, 200),
    temperature: float = 0.07,
    num_classes: int = 1000,
    train_chunk_size: int = 16384,
    query_chunk_size: int = 2048,
    device: torch.device | str = "cpu",
    bank_device: str = "auto",
    skip_first_nn: bool = False,
) -> dict[str, Any]:
    """Run DINOv3's weighted-cosine k-NN without constructing a full matrix.

    Similarities are cosine similarities because both banks are L2-normalized.
    For each query, only the global ``max(ks)`` neighbors are retained.  Their
    softmax weights use the official DINOv3 temperature before class voting.
    """

    if train_features.ndim != 2 or query_features.ndim != 2:
        raise ValueError("Feature banks must have shape [N, D]")
    if train_features.shape[1] != query_features.shape[1]:
        raise ValueError("Train/query feature dimensions differ")
    if len(train_features) != len(train_labels):
        raise ValueError("Train feature/label lengths differ")
    if len(query_features) != len(query_labels):
        raise ValueError("Query feature/label lengths differ")
    if len(train_features) == 0 or len(query_features) == 0:
        raise ValueError("k-NN requires non-empty train and query banks")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if train_chunk_size <= 0 or query_chunk_size <= 0:
        raise ValueError("chunk sizes must be positive")
    requested_ks = sorted({int(k) for k in ks})
    if not requested_ks or requested_ks[0] <= 0:
        raise ValueError("ks must contain positive integers")

    compute_device = torch.device(device)
    if compute_device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    max_k_requested = max(requested_ks) + (1 if skip_first_nn else 0)
    max_k = min(max_k_requested, len(train_features))
    effective_ks = {k: min(k, len(train_features)) for k in requested_ks}
    if skip_first_nn and max_k < 2:
        raise ValueError("skip_first_nn requires at least two train samples")

    target_classes = int(num_classes)
    if target_classes <= 0:
        raise ValueError("num_classes must be positive")
    if int(train_labels.min()) < 0 or int(query_labels.min()) < 0:
        raise ValueError("Labels must be non-negative")
    observed_max = max(int(train_labels.max()), int(query_labels.max()))
    if observed_max >= target_classes:
        raise ValueError(
            f"Observed label {observed_max} is outside num_classes={target_classes}"
        )

    bank_target = _choose_bank_device(
        bank_device,
        device=compute_device,
        n_features=len(train_features),
        feature_dim=int(train_features.shape[1]),
    )
    # Keeping the whole bank on GPU is much faster on an A800; train_chunk_size
    # remains in force so the similarity GEMM itself is bounded.  In CPU mode,
    # each train chunk is copied only for the current query chunk.
    train_on_device = (
        train_features.to(bank_target, non_blocking=True)
        if bank_target.type == "cuda"
        else train_features
    )
    labels_cpu = train_labels.to(dtype=torch.long, device="cpu")
    top1_correct = {k: 0 for k in requested_ks}
    top5_correct = {k: 0 for k in requested_ks}
    total = 0

    for q_start in range(0, len(query_features), query_chunk_size):
        q_end = min(q_start + query_chunk_size, len(query_features))
        query = query_features[q_start:q_end].to(compute_device, non_blocking=True)
        best_sims = torch.full(
            (q_end - q_start, max_k),
            -torch.inf,
            dtype=torch.float32,
            device=compute_device,
        )
        best_labels = torch.zeros(
            (q_end - q_start, max_k), dtype=torch.long, device=compute_device
        )
        for t_start in range(0, len(train_features), train_chunk_size):
            t_end = min(t_start + train_chunk_size, len(train_features))
            train_chunk = train_on_device[t_start:t_end]
            if train_chunk.device != compute_device:
                train_chunk = train_chunk.to(compute_device, non_blocking=True)
            similarity = torch.mm(query, train_chunk.T)
            local_k = min(max_k, similarity.shape[1])
            local_sims, local_indices = torch.topk(
                similarity, k=local_k, dim=1, largest=True, sorted=True
            )
            local_labels = labels_cpu[t_start:t_end][local_indices.cpu()].to(
                compute_device, non_blocking=True
            )
            merged_sims = torch.cat((best_sims, local_sims), dim=1)
            merged_labels = torch.cat((best_labels, local_labels), dim=1)
            best_sims, keep = torch.topk(
                merged_sims, k=max_k, dim=1, largest=True, sorted=True
            )
            best_labels = torch.gather(merged_labels, 1, keep)

        if skip_first_nn:
            best_sims = best_sims[:, 1:]
            best_labels = best_labels[:, 1:]
        weights = F.softmax(best_sims / float(temperature), dim=1)
        targets = query_labels[q_start:q_end].to(compute_device, non_blocking=True)
        for requested_k in requested_ks:
            k = min(effective_ks[requested_k], best_labels.shape[1])
            votes = torch.zeros(
                (len(targets), target_classes),
                dtype=weights.dtype,
                device=compute_device,
            )
            votes.scatter_add_(
                1,
                best_labels[:, :k],
                weights[:, :k],
            )
            prediction = votes.argmax(dim=1)
            top1_correct[requested_k] += int((prediction == targets).sum().item())
            top5 = votes.topk(k=min(5, target_classes), dim=1, largest=True).indices
            top5_correct[requested_k] += int(
                (top5 == targets.unsqueeze(1)).any(dim=1).sum().item()
            )
        total += len(targets)

    metrics: dict[str, float] = {}
    for k in requested_ks:
        metrics[f"knn@{k}_top1"] = 100.0 * top1_correct[k] / total
        metrics[f"knn@{k}_top5"] = 100.0 * top5_correct[k] / total
    return {
        "metrics": metrics,
        # Keep integer counts alongside percentages.  Distributed callbacks
        # aggregate these exact counts with all_reduce instead of averaging
        # already-rounded per-rank percentages.
        "correct_top1": {str(k): int(top1_correct[k]) for k in requested_ks},
        "correct_top5": {str(k): int(top5_correct[k]) for k in requested_ks},
        "num_queries": int(total),
        "num_train_features": int(len(train_features)),
        "effective_k": {str(k): int(effective_ks[k]) for k in requested_ks},
        "temperature": float(temperature),
        "train_chunk_size": int(train_chunk_size),
        "query_chunk_size": int(query_chunk_size),
        "bank_device": str(bank_target),
    }


@torch.inference_mode()
def feature_bank(model, dataset, batch_size, workers, device):
    loader = DataLoader(
        dataset, batch_size=batch_size, num_workers=workers, pin_memory=True
    )
    bank = None
    labels = torch.empty(len(dataset), dtype=torch.long)
    offset = 0
    for batch in loader:
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            features = model(batch["img"].to(device, non_blocking=True))
        features = F.normalize(features.float(), dim=1).cpu()
        if bank is None:
            bank = torch.empty(len(dataset), features.shape[1])
        end = offset + len(features)
        bank[offset:end] = features
        labels[offset:end] = batch["target"]
        offset = end
    if bank is None or offset != len(dataset):
        raise ValueError("Incomplete feature bank")
    return bank, labels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["B", "L1", "L2", "L3"], required=True)
    p.add_argument(
        "--data", type=Path, required=True, help="Parent of train.lmdb and val.lmdb"
    )
    p.add_argument("--weights", type=Path, help="Defaults to the released backbone")
    p.add_argument("--size", type=int, choices=[256, 512], default=256)
    p.add_argument("--k", type=int, nargs="+", default=[10, 20, 100, 200])
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, help="Limit each split for a pipeline check")
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    device = torch.device(args.device)
    model = load_backbone(args.model, weights=args.weights, device=device)
    cfg = Namespace(data=Namespace(root=args.data))
    transform = build_eval_transform(args.size)
    banks = []
    for train in (True, False):
        dataset = ImageFolderLMDB(cfg, train=train, transform=transform)
        if args.limit:
            count = min(len(dataset), args.limit)
            dataset = Subset(
                dataset,
                torch.linspace(0, len(dataset) - 1, count, dtype=torch.long).tolist(),
            )
        banks.extend(
            feature_bank(model, dataset, args.batch_size, args.workers, device)
        )
    print(json.dumps(weighted_knn(*banks, ks=args.k, device=device), indent=2))


if __name__ == "__main__":
    main()
