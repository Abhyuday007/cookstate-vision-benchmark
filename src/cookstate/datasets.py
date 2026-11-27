from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class StateImageDataset(Dataset):
    """Image dataset backed by a committed split CSV and uncommitted image root."""

    def __init__(self, frame: pd.DataFrame, image_root: str | Path, transform, labels: list[str]):
        self.frame = frame.reset_index(drop=True)
        self.image_root = Path(image_root)
        self.transform = transform
        self.label_to_index = {label: index for index, label in enumerate(labels)}

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        with Image.open(self.image_root / row["path"]) as image:
            pixels = self.transform(image.convert("RGB"))
        return pixels, self.label_to_index[row["state"]], str(row["image_id"])


def encode_labels(values: list[str], labels: list[str]) -> list[int]:
    """Encode labels using the project-wide stable class order."""
    mapping = {label: index for index, label in enumerate(labels)}
    return [mapping[value] for value in values]


def decode_labels(values: list[int], labels: list[str]) -> list[str]:
    """Decode class indices using the project-wide stable class order."""
    return [labels[value] for value in values]

