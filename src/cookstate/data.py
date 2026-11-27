from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError

from .utils import sha256_file

LOGGER = logging.getLogger(__name__)
REQUIRED_COLUMNS = {"image_id", "path", "state", "object"}


def load_metadata(path: str | Path, valid_states: list[str]) -> pd.DataFrame:
    """Load metadata, enforce its schema, and normalize nullable object labels."""
    frame = pd.read_csv(path, dtype={"image_id": str, "path": str, "state": str, "object": str})
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Metadata is missing columns: {sorted(missing)}")
    if frame["image_id"].duplicated().any():
        raise ValueError("image_id values must be unique")
    unknown = sorted(set(frame["state"].dropna()) - set(valid_states))
    if unknown:
        raise ValueError(f"Unknown state labels: {unknown}")
    frame["object"] = frame["object"].fillna("").str.strip()
    return frame


def inspect_images(
    metadata: pd.DataFrame,
    image_root: str | Path,
    *,
    compute_sha256: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate image files and return a clean manifest plus a rejection log."""
    import imagehash

    root = Path(image_root)
    valid_rows: list[dict[str, object]] = []
    rejected_rows: list[dict[str, str]] = []
    for row in metadata.to_dict("records"):
        path = root / str(row["path"])
        try:
            with Image.open(path) as image:
                image.load()
                width, height = image.size
                rgb = image.convert("RGB")
                perceptual_hash = str(imagehash.phash(rgb, hash_size=8))
            item = dict(row)
            item.update(
                {
                    "width": width,
                    "height": height,
                    "phash": perceptual_hash,
                    "sha256": sha256_file(path) if compute_sha256 else "",
                }
            )
            valid_rows.append(item)
        except (FileNotFoundError, OSError, UnidentifiedImageError) as exc:
            rejected_rows.append({"image_id": str(row["image_id"]), "reason": str(exc)})
    return pd.DataFrame(valid_rows), pd.DataFrame(rejected_rows, columns=["image_id", "reason"])


def hamming_distance(left: str, right: str) -> int:
    """Compute Hamming distance between two equal-width hexadecimal hashes."""
    if len(left) != len(right):
        raise ValueError("Hash widths differ")
    return (int(left, 16) ^ int(right, 16)).bit_count()


class _DisjointSet:
    def __init__(self, values: list[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def assign_duplicate_groups(manifest: pd.DataFrame, threshold: int = 6) -> pd.DataFrame:
    """Group perceptually similar images so a group cannot cross split boundaries."""
    result = manifest.copy()
    ids = result["image_id"].astype(str).tolist()
    hashes = result["phash"].astype(str).tolist()
    groups = _DisjointSet(ids)
    for left_index, left_hash in enumerate(hashes):
        for right_index in range(left_index + 1, len(hashes)):
            if hamming_distance(left_hash, hashes[right_index]) <= threshold:
                groups.union(ids[left_index], ids[right_index])
    roots = [groups.find(image_id) for image_id in ids]
    stable_ids = {root: f"dup_{index:06d}" for index, root in enumerate(sorted(set(roots)))}
    result["duplicate_group"] = [stable_ids[root] for root in roots]
    return result


def prepare_manifest(
    metadata_csv: str | Path,
    image_root: str | Path,
    output_csv: str | Path,
    valid_states: list[str],
    threshold: int = 6,
) -> pd.DataFrame:
    """Build and persist the validated, duplicate-grouped dataset manifest."""
    metadata = load_metadata(metadata_csv, valid_states)
    manifest, rejected = inspect_images(metadata, image_root)
    if manifest.empty:
        raise ValueError("No valid images were found")
    manifest = assign_duplicate_groups(manifest, threshold)
    destination = Path(output_csv)
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(destination, index=False)
    rejected.to_csv(destination.with_name("rejected_images.csv"), index=False)
    LOGGER.info("Kept %d images and rejected %d", len(manifest), len(rejected))
    return manifest

