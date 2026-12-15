from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from recaploc.models import RecapLocViT


IMAGE_KEYS = ("image", "image_path", "frame", "filename")


def read_manifest(path: Path, require_pose: bool) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"Manifest has no header: {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    image_key = next((key for key in IMAGE_KEYS if key in (reader.fieldnames or [])), None)
    if image_key is None:
        raise ValueError(f"{path} needs an image, image_path, frame, or filename column.")
    resolved = []
    for index, row in enumerate(rows):
        image_value = Path(row[image_key])
        if not image_value.is_absolute():
            image_value = path.parent / image_value
        item = {"image_path": image_value.resolve(), "row": row, "index": index}
        if require_pose:
            try:
                item["xy"] = np.asarray([float(row["x"]), float(row["y"])], dtype=np.float64)
            except (KeyError, ValueError) as exc:
                raise ValueError(f"Reference manifest needs numeric x and y columns: {path}") from exc
            theta = row.get("theta", "")
            item["theta"] = float(theta) if theta not in (None, "") else np.nan
        resolved.append(item)
    return resolved


def infer_items(model, items: list[dict], device: torch.device, batch_size: int):
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )
    all_xy, all_heading, all_descriptors = [], [], []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            images = []
            for item in chunk:
                if not item["image_path"].is_file():
                    raise FileNotFoundError(item["image_path"])
                with Image.open(item["image_path"]) as image:
                    images.append(transform(image.convert("L")))
            output = model(torch.stack(images).to(device))
            all_xy.append(output["xy"].cpu().numpy())
            all_heading.append(output["heading_cs"].cpu().numpy())
            all_descriptors.append(output["descriptor"].cpu().numpy())
    return (
        np.concatenate(all_xy),
        np.concatenate(all_heading),
        np.concatenate(all_descriptors),
    )


def heading_angle(vector: np.ndarray) -> float:
    return float(np.arctan2(vector[1], vector[0]))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run shared-ViT APR, global descriptor retrieval, kinematic filtering, and hard loop correction."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference_manifest", type=Path, required=True)
    parser.add_argument("--query_manifest", type=Path, required=True)
    parser.add_argument("--output_csv", type=Path, default=Path("outputs/localization.csv"))
    parser.add_argument("--similarity_threshold", type=float, default=0.85)
    parser.add_argument("--v_max", type=float, required=True, help="Paper's maximum allowed per-step displacement.")
    parser.add_argument("--dt", type=float, default=1.0, help="Fallback time interval between query rows.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    saved_args = checkpoint.get("args", {})
    model = RecapLocViT(
        pretrained=False,
        embed_dim=int(saved_args.get("embed_dim", 256)),
        pool=saved_args.get("pool", "mean"),
    ).to(device)
    state = checkpoint.get("model", checkpoint)
    model.load_state_dict(state, strict=True)

    references = read_manifest(args.reference_manifest, require_pose=True)
    queries = read_manifest(args.query_manifest, require_pose=False)
    ref_xy = np.stack([item["xy"] for item in references])
    ref_theta = np.asarray([item["theta"] for item in references], dtype=np.float64)
    _, _, ref_desc = infer_items(model, references, device, args.batch_size)
    raw_xy, raw_heading, query_desc = infer_items(model, queries, device, args.batch_size)

    final_xy = np.zeros_like(raw_xy, dtype=np.float64)
    kinematic_xy = np.zeros_like(raw_xy, dtype=np.float64)
    final_heading = np.zeros(len(queries), dtype=np.float64)
    matched_index = np.full(len(queries), -1, dtype=np.int64)
    matched_score = np.full(len(queries), np.nan, dtype=np.float64)
    loop_accepted = np.zeros(len(queries), dtype=bool)
    velocity = np.zeros(2, dtype=np.float64)
    previous_position = None
    previous_time = None

    for index, item in enumerate(queries):
        row = item["row"]
        timestamp = row.get("time_s", "")
        if timestamp not in (None, ""):
            current_time = float(timestamp)
            delta_t = args.dt if previous_time is None else max(current_time - previous_time, 1e-9)
        else:
            current_time = None
            delta_t = args.dt

        if previous_position is None:
            kinematic_xy[index] = raw_xy[index]
        else:
            displacement = np.linalg.norm(raw_xy[index] - previous_position)
            if displacement > args.v_max:
                kinematic_xy[index] = previous_position + velocity * delta_t
            else:
                kinematic_xy[index] = raw_xy[index]

        similarities = ref_desc @ query_desc[index]
        best_index = int(np.argmax(similarities))
        best_score = float(similarities[best_index])
        matched_index[index] = best_index
        matched_score[index] = best_score
        if best_score > args.similarity_threshold:
            final_xy[index] = ref_xy[best_index]
            loop_accepted[index] = True
            if np.isfinite(ref_theta[best_index]):
                final_heading[index] = ref_theta[best_index]
            else:
                final_heading[index] = heading_angle(raw_heading[index])
        else:
            final_xy[index] = kinematic_xy[index]
            final_heading[index] = heading_angle(raw_heading[index])

        if previous_position is not None and not loop_accepted[index]:
            velocity = (final_xy[index] - previous_position) / delta_t
        previous_position = final_xy[index].copy()
        if current_time is not None:
            previous_time = current_time

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "query_index",
                "image",
                "apr_x",
                "apr_y",
                "kinematic_x",
                "kinematic_y",
                "final_x",
                "final_y",
                "final_theta_rad",
                "matched_reference_index",
                "similarity",
                "loop_accepted",
            ]
        )
        for index, item in enumerate(queries):
            writer.writerow(
                [
                    index,
                    str(item["image_path"]),
                    raw_xy[index, 0],
                    raw_xy[index, 1],
                    kinematic_xy[index, 0],
                    kinematic_xy[index, 1],
                    final_xy[index, 0],
                    final_xy[index, 1],
                    final_heading[index],
                    matched_index[index],
                    matched_score[index],
                    int(loop_accepted[index]),
                ]
            )
    print(f"Saved {len(queries)} localized poses to {args.output_csv}")


if __name__ == "__main__":
    main()
