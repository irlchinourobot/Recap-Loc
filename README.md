# Recap-Loc

Code for the method described in “Recap-Loc: Recollective-Capture ViT for Drift-Free TIR Loop Closure.”

![Figure 1. Overview of the proposed Recap-Loc framework for drift-free thermal localization.](docs/figures/figure1_framework.png)

*Figure 1. Overview of the proposed Recap-Loc framework for drift-free thermal localization.*

## Method

One shared, one-channel ViT produces a global image feature. Two heads use that feature:

- The pose head predicts planar position and a normalized heading vector [cos(theta), sin(theta)].
- The retrieval head produces an L2-normalized place descriptor.

At localization time, the system predicts pose and descriptor, applies a constant-velocity kinematic filter, retrieves the globally most similar stored descriptor, and hard-replaces the filtered pose when cosine similarity exceeds the validation threshold.

## Code layout

- src/recaploc/models/multitask_vit.py — shared ViT backbone and pose/retrieval heads.
- src/recaploc/data/pose_dataset.py — image/odometry pairing.
- src/recaploc/inference.py — APR, kinematic filtering, global retrieval, and hard loop correction.
- docs/METHOD.md — paper-to-code mapping for the localization method.

## Install

Use Python 3.10 or newer. Install a PyTorch build appropriate for your CUDA setup, then install this package:

    python -m pip install -e .

The model initializes from the ImageNet-pretrained ViT through timm. These pretrained weights are fetched at runtime and are not stored in this repository.

## Data

The data root must contain sequence image folders and synchronized odometry files, for example:

    data/STherO_valley/
      frames1_left/
      frames1_right/
      frames3_left/
      synced_odometry1.txt
      synced_odometry3.txt

Odometry files need tab-separated frame_file, x, y, and either theta (degrees) or cos/sin columns. No image dataset, manifest, checkpoint, or learned weight is included.

## Localization and loop correction

Prepare two CSV manifests. The reference manifest must contain image path, x, y, and optionally theta in radians. The query manifest must contain image path and may contain time_s. Relative image paths are resolved from the manifest directory. The reference traversal supplies the fixed descriptor/pose memory; query rows are processed in order.

    python -m recaploc.inference --checkpoint outputs/recaploc/best_checkpoint.pth --reference_manifest data/reference.csv --query_manifest data/query.csv --v_max <Vmax_position_units_per_step> --similarity_threshold 0.85 --output_csv outputs/localization.csv

If query timestamps are absent, --dt is used for the constant-velocity prediction. Vmax is interpreted literally as a maximum per-step displacement, matching the manuscript's filter equation. The kinematic filter runs before retrieval correction. A match is accepted only when the global maximum cosine similarity is strictly greater than the threshold.

No license file is included. Choose a license before making the repository public.
