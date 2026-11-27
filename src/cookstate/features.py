from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from .datasets import StateImageDataset
from .models import create_clip_model, create_timm_model
from .utils import seed_everything


def _default_eval_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def extract_features(config: dict, model_key: str, split_name: str) -> Path:
    """Extract frozen features once and cache them with labels and image identifiers."""
    seed_everything(int(config["project"]["seed"]))
    model_config = config["models"][model_key]
    image_size = int(config["training"]["image_size"])
    if model_key == "clip":
        model, transform, _ = create_clip_model(
            model_config["model_name"], model_config["pretrained_tag"]
        )
    else:
        model = create_timm_model(
            model_config["model_name"], 0, True, features_only=True, image_size=image_size
        )
        transform = _default_eval_transform(image_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval().to(device)
    frame = pd.read_csv(f"data/splits/{split_name}.csv", dtype={"image_id": str})
    dataset = StateImageDataset(
        frame, config["data"]["image_root"], transform, config["project"]["states"]
    )
    loader = DataLoader(dataset, batch_size=int(config["training"]["batch_size"]), shuffle=False)
    features, targets, identifiers = [], [], []
    with torch.inference_mode():
        for inputs, labels, image_ids in loader:
            features.append(model(inputs.to(device)).detach().cpu().numpy())
            targets.append(labels.numpy())
            identifiers.extend(image_ids)
    output = Path("data/features") / f"{model_key}_{split_name}.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        features=np.concatenate(features),
        labels=np.concatenate(targets),
        image_ids=np.asarray(identifiers),
        splits=frame["split"].astype(str).to_numpy(dtype="U"),
    )
    return output

