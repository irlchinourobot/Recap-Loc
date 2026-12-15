from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset


def parse_frame_id(filename: str) -> int:
    match = re.search(r"(\d+)", Path(filename).name)
    return int(match.group(1)) if match else -1


def build_seq_frame_dirs(data_root: Path, sequence: int, multi_view: bool) -> list[Path]:
    mono = data_root / f"frames{sequence}"
    left = data_root / f"frames{sequence}_left"
    right = data_root / f"frames{sequence}_right"
    if multi_view:
        folders = [path for path in (left, right) if path.is_dir()]
        if folders:
            return folders
    if left.is_dir():
        return [left]
    if mono.is_dir():
        return [mono]
    return []


class PoseDatasetMultiDir(Dataset):
    """Thermal frames paired with planar odometry from one sequence."""

    def __init__(
        self,
        frames_dirs: list[Path],
        odom_txt: Path,
        transform=None,
        norm_scale: float | None = None,
    ) -> None:
        self.transform = transform
        self.samples: list[tuple[str, float, float, float, int]] = []
        frame_dirs = [Path(path) for path in frames_dirs]
        with Path(odom_txt).open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            if not reader.fieldnames:
                raise ValueError(f"Odometry file has no header: {odom_txt}")
            for row in reader:
                filename = (row.get("frame_file") or row.get("image") or row.get("img") or "").strip()
                if not filename:
                    continue
                try:
                    x = float(row["x"])
                    y = float(row["y"])
                    if norm_scale is not None:
                        x /= norm_scale
                        y /= norm_scale
                    if row.get("cos") not in (None, "") and row.get("sin") not in (None, ""):
                        theta = math.atan2(float(row["sin"]), float(row["cos"]))
                    elif row.get("theta") not in (None, ""):
                        theta = math.radians(float(row["theta"]))
                    elif row.get("yaw") not in (None, ""):
                        theta = math.radians(float(row["yaw"]))
                    else:
                        raise ValueError("Missing heading")
                    frame_id = parse_frame_id(filename)
                except (KeyError, TypeError, ValueError):
                    continue

                matching_paths = [folder / filename for folder in frame_dirs if (folder / filename).is_file()]
                for image_path in matching_paths:
                    self.samples.append((str(image_path), x, y, theta, frame_id))

        if not self.samples:
            raise RuntimeError(f"No valid image/odometry pairs in {frames_dirs} and {odom_txt}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, x, y, theta, frame_id = self.samples[index]
        with Image.open(image_path) as image:
            image = image.convert("L")
            if self.transform is not None:
                image = self.transform(image)
        return (
            image,
            torch.tensor([x, y], dtype=torch.float32),
            torch.tensor(theta, dtype=torch.float32),
            torch.tensor(frame_id, dtype=torch.long),
        )
