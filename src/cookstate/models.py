from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import nn


class FeatureModel(nn.Module):
    """Wrap a backbone and normalize its output to a two-dimensional feature tensor."""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.backbone(inputs)
        if isinstance(output, dict):
            output = output.get("x_norm_clstoken", next(iter(output.values())))
        if output.ndim > 2:
            output = output.mean(dim=tuple(range(2, output.ndim)))
        return output


def create_timm_model(
    model_name: str,
    num_classes: int,
    pretrained: bool,
    features_only: bool = False,
    image_size: int = 224,
) -> nn.Module:
    """Create a timm backbone for fine-tuning or frozen feature extraction."""
    import timm

    options = {
        "pretrained": pretrained,
        "num_classes": 0 if features_only else num_classes,
    }
    if features_only and "patch" in model_name:
        options["img_size"] = image_size
    model = timm.create_model(model_name, **options)
    return FeatureModel(model) if features_only else model


def create_clip_model(model_name: str, pretrained_tag: str) -> tuple[nn.Module, Callable, Any]:
    """Create an OpenCLIP image encoder and return its official preprocessing."""
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained_tag
    )

    class ClipImageEncoder(nn.Module):
        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            return model.encode_image(inputs, normalize=True)

    return ClipImageEncoder(), preprocess, model

