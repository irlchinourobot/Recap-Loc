from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class RecapLocViT(nn.Module):
    """Shared one-channel ViT with planar pose and place-descriptor heads."""

    def __init__(
        self,
        model_name: str = "vit_base_patch16_224",
        pretrained: bool = True,
        embed_dim: int = 256,
        pool: str = "mean",
        dropout: float = 0.1,
        hidden_dim: int = 512,
    ) -> None:
        super().__init__()
        if pool not in {"mean", "cls"}:
            raise ValueError("pool must be 'mean' or 'cls'")
        self.pool = pool
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)

        patch_proj = self.backbone.patch_embed.proj
        if patch_proj.in_channels == 3:
            one_channel_proj = nn.Conv2d(
                in_channels=1,
                out_channels=patch_proj.out_channels,
                kernel_size=patch_proj.kernel_size,
                stride=patch_proj.stride,
                padding=patch_proj.padding,
                bias=patch_proj.bias is not None,
            )
            with torch.no_grad():
                one_channel_proj.weight.copy_(patch_proj.weight.mean(dim=1, keepdim=True))
                if patch_proj.bias is not None:
                    one_channel_proj.bias.copy_(patch_proj.bias)
            self.backbone.patch_embed.proj = one_channel_proj

        feature_dim = int(getattr(self.backbone, "num_features", 768))
        self.pose_head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 4),
        )
        self.retrieval_head = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, embed_dim),
        )

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        tokens = self.backbone.forward_features(image)
        if tokens.ndim == 3:
            feature = tokens[:, 0] if self.pool == "cls" else tokens[:, 1:].mean(dim=1)
        elif tokens.ndim == 2:
            feature = tokens
        else:
            raise ValueError(f"Unexpected ViT feature shape: {tuple(tokens.shape)}")

        pose = self.pose_head(feature)
        heading = F.normalize(pose[:, 2:4], p=2, dim=1, eps=1e-8)
        descriptor = F.normalize(self.retrieval_head(feature), p=2, dim=1, eps=1e-8)
        return {"xy": pose[:, :2], "heading_cs": heading, "descriptor": descriptor}
