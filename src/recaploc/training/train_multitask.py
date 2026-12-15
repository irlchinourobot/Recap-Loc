from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import transforms

from recaploc.data import PoseDatasetMultiDir, build_seq_frame_dirs
from recaploc.models import RecapLocViT


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SpatialTripletPoseDataset(Dataset):
    """Samples anchor/near-positive/far-negative images from pose-labelled frames."""

    def __init__(
        self,
        pose_dataset: ConcatDataset,
        positive_radius: float,
        negative_radius: float,
        seed: int,
    ) -> None:
        self.pose_dataset = pose_dataset
        self.records = [record for dataset in pose_dataset.datasets for record in dataset.samples]
        self.positive_radius = float(positive_radius)
        self.negative_radius = float(negative_radius)
        self.rng = random.Random(seed)
        if not self.records:
            raise ValueError("No pose-labelled frames were found.")
        if self.positive_radius <= 0 or self.negative_radius <= self.positive_radius:
            raise ValueError("Require 0 < positive_radius < negative_radius.")
        self.xy = np.asarray([[record[1], record[2]] for record in self.records], dtype=np.float64)
        cell_size = self.positive_radius
        self.cells: dict[tuple[int, int], list[int]] = defaultdict(list)
        for index, point in enumerate(self.xy):
            cell = (math.floor(point[0] / cell_size), math.floor(point[1] / cell_size))
            self.cells[cell].append(index)

    def __len__(self) -> int:
        return len(self.records)

    def _positive(self, anchor_index: int) -> int:
        x, y = self.xy[anchor_index]
        cx = math.floor(x / self.positive_radius)
        cy = math.floor(y / self.positive_radius)
        candidates: list[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                candidates.extend(self.cells.get((cx + dx, cy + dy), []))
        candidates = [
            idx for idx in candidates
            if idx != anchor_index
            and np.linalg.norm(self.xy[idx] - self.xy[anchor_index]) <= self.positive_radius
        ]
        if not candidates:
            raise RuntimeError(
                f"No positive within {self.positive_radius}m for training frame {anchor_index}; "
                "add nearby frames or increase --positive_radius."
            )
        return self.rng.choice(candidates)

    def _negative(self, anchor_index: int) -> int:
        for _ in range(2000):
            candidate = self.rng.randrange(len(self.records))
            if np.linalg.norm(self.xy[candidate] - self.xy[anchor_index]) >= self.negative_radius:
                return candidate
        raise RuntimeError(
            f"Could not sample a negative at least {self.negative_radius}m away; "
            "add more spatially distributed training frames or lower --negative_radius."
        )

    def __getitem__(self, anchor_index: int):
        positive_index = self._positive(anchor_index)
        negative_index = self._negative(anchor_index)
        examples = [
            self.pose_dataset[index]
            for index in (anchor_index, positive_index, negative_index)
        ]
        return tuple(item for example in examples for item in example[:3])


def pose_loss(outputs: dict[str, torch.Tensor], xy: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    target_heading = torch.stack((torch.cos(theta), torch.sin(theta)), dim=1)
    return F.smooth_l1_loss(outputs["xy"], xy) + F.smooth_l1_loss(
        outputs["heading_cs"], target_heading
    )


def semihard_triplet_loss(
    anchor: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    anchor_xy: torch.Tensor,
    negative_xy: torch.Tensor,
    margin: float,
    negative_radius: float,
) -> torch.Tensor:
    """Squared-L2 triplet loss with batch semi-hard negatives that remain spatially distant."""
    d_ap = torch.sum((anchor - positive) ** 2, dim=1)
    d_an = torch.sum((anchor[:, None, :] - negative[None, :, :]) ** 2, dim=2)
    spatially_far = torch.cdist(anchor_xy, negative_xy) >= negative_radius
    semi_hard = spatially_far & (d_an > d_ap[:, None]) & (d_an < d_ap[:, None] + margin)
    farther = spatially_far & (d_an > d_ap[:, None])

    selected = []
    for row in range(anchor.shape[0]):
        mask = semi_hard[row]
        if not torch.any(mask):
            mask = farther[row]
        if not torch.any(mask):
            mask = spatially_far[row]
        candidate_distances = d_an[row].masked_fill(~mask, float("inf"))
        selected.append(torch.min(candidate_distances))
    d_selected = torch.stack(selected)
    return F.relu(d_ap - d_selected + margin).mean()


def build_pose_dataset(
    data_root: Path,
    sequences: Sequence[int],
    transform,
    multi_view: bool,
    norm_scale: float | None,
) -> ConcatDataset:
    datasets = []
    for sequence in sequences:
        frame_dirs = build_seq_frame_dirs(data_root, int(sequence), multi_view=multi_view)
        odometry = data_root / f"synced_odometry{sequence}.txt"
        if not frame_dirs or not odometry.is_file():
            raise FileNotFoundError(
                f"Missing frames or odometry for sequence {sequence} under {data_root}"
            )
        datasets.append(
            PoseDatasetMultiDir(
                frames_dirs=frame_dirs,
                odom_txt=odometry,
                transform=transform,
                norm_scale=norm_scale,
            )
        )
    return ConcatDataset(datasets)


@torch.no_grad()
def evaluate_pose(model, loader, device: torch.device) -> dict[str, float]:
    model.eval()
    squared_error_sum = 0.0
    absolute_error_sum = 0.0
    count = 0
    for images, xy, theta, _ in loader:
        images, xy = images.to(device), xy.to(device)
        outputs = model(images)
        errors = torch.linalg.vector_norm(outputs["xy"] - xy, dim=1)
        squared_error_sum += float(torch.sum(errors**2).item())
        absolute_error_sum += float(torch.sum(errors).item())
        count += int(errors.numel())
    if count == 0:
        raise RuntimeError("Validation set is empty.")
    return {
        "position_rmse": math.sqrt(squared_error_sum / count),
        "position_mean_error": absolute_error_sum / count,
        "samples": float(count),
    }


def train_epoch(model, loader, optimizer, scaler, device, args) -> dict[str, float]:
    model.train()
    sums = defaultdict(float)
    steps = 0
    for batch in loader:
        (a_img, a_xy, a_theta, p_img, p_xy, p_theta, n_img, n_xy, n_theta) = batch
        a_img, p_img, n_img = (x.to(device, non_blocking=True) for x in (a_img, p_img, n_img))
        a_xy, p_xy, n_xy = (x.to(device, non_blocking=True) for x in (a_xy, p_xy, n_xy))
        a_theta, p_theta, n_theta = (
            x.to(device, non_blocking=True) for x in (a_theta, p_theta, n_theta)
        )
        optimizer.zero_grad(set_to_none=True)
        use_amp = args.amp and device.type == "cuda"
        with torch.cuda.amp.autocast(enabled=use_amp):
            out_a, out_p, out_n = model(a_img), model(p_img), model(n_img)
            loss_pose = (
                pose_loss(out_a, a_xy, a_theta)
                + pose_loss(out_p, p_xy, p_theta)
                + pose_loss(out_n, n_xy, n_theta)
            ) / 3.0
            loss_retrieval = semihard_triplet_loss(
                out_a["descriptor"],
                out_p["descriptor"],
                out_n["descriptor"],
                a_xy,
                n_xy,
                margin=args.margin,
                negative_radius=args.negative_radius,
            )
            loss = loss_pose + args.lambda_retrieval * loss_retrieval
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        sums["loss"] += float(loss.detach().item())
        sums["pose_loss"] += float(loss_pose.detach().item())
        sums["retrieval_loss"] += float(loss_retrieval.detach().item())
        steps += 1
    if not steps:
        raise RuntimeError("Training loader produced no batches.")
    return {key: value / steps for key, value in sums.items()}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Jointly train the shared Recap-Loc ViT for APR and place retrieval."
    )
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--train_seqs", type=int, nargs="+", required=True)
    parser.add_argument("--val_seq", type=int, required=True)
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/recaploc"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--lambda_retrieval", type=float, required=True)
    parser.add_argument("--margin", type=float, required=True)
    parser.add_argument("--positive_radius", type=float, required=True)
    parser.add_argument("--negative_radius", type=float, required=True)
    parser.add_argument("--norm_scale", type=float, default=None)
    parser.add_argument("--embed_dim", type=int, default=256)
    parser.add_argument("--pool", choices=("mean", "cls"), default="mean")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--multi_view_train", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--no_pretrained", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )

    train_pose = build_pose_dataset(
        args.data_root, args.train_seqs, transform, args.multi_view_train, args.norm_scale
    )
    joint_dataset = SpatialTripletPoseDataset(
        train_pose, args.positive_radius, args.negative_radius, args.seed
    )
    val_pose = build_pose_dataset(args.data_root, [args.val_seq], transform, False, args.norm_scale)
    train_loader = DataLoader(
        joint_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    val_loader = DataLoader(
        val_pose,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = RecapLocViT(
        pretrained=not args.no_pretrained, embed_dim=args.embed_dim, pool=args.pool
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")
    best_rmse = float("inf")
    log_path = args.out_dir / "training_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "epoch",
                "loss",
                "pose_loss",
                "retrieval_loss",
                "val_position_rmse",
                "val_position_mean_error",
            ],
        )
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            train_metrics = train_epoch(model, train_loader, optimizer, scaler, device, args)
            val_metrics = evaluate_pose(model, val_loader, device)
            row = {
                "epoch": epoch,
                "loss": train_metrics["loss"],
                "pose_loss": train_metrics["pose_loss"],
                "retrieval_loss": train_metrics["retrieval_loss"],
                "val_position_rmse": val_metrics["position_rmse"],
                "val_position_mean_error": val_metrics["position_mean_error"],
            }
            writer.writerow(row)
            handle.flush()
            print(json.dumps(row, ensure_ascii=False))
            checkpoint = {
                "model": model.state_dict(),
                "epoch": epoch,
                "args": vars(args) | {"data_root": str(args.data_root), "out_dir": str(args.out_dir)},
                "validation": val_metrics,
            }
            torch.save(checkpoint, args.out_dir / "last_checkpoint.pth")
            if val_metrics["position_rmse"] < best_rmse:
                best_rmse = val_metrics["position_rmse"]
                torch.save(checkpoint, args.out_dir / "best_checkpoint.pth")


if __name__ == "__main__":
    main()
