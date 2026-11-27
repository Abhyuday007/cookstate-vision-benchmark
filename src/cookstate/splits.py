from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


def _assign_groups(
    frame: pd.DataFrame,
    ratios: tuple[float, ...],
    names: tuple[str, ...],
    seed: int,
) -> pd.DataFrame:
    """Assign whole duplicate groups while approximately preserving class ratios."""
    if len(ratios) != len(names) or not np.isclose(sum(ratios), 1.0):
        raise ValueError("Split ratios and names must align and sum to one")
    rng = np.random.default_rng(seed)
    labels = sorted(frame["state"].unique())
    totals = Counter(frame["state"])
    target_size = np.array(ratios) * len(frame)
    target_class = {label: np.array(ratios) * totals[label] for label in labels}
    groups = []
    for group_id, group in frame.groupby("duplicate_group", sort=True):
        counts = Counter(group["state"])
        groups.append((str(group_id), len(group), counts))
    rng.shuffle(groups)
    groups.sort(key=lambda item: item[1], reverse=True)
    sizes = np.zeros(len(names))
    class_counts = {label: np.zeros(len(names)) for label in labels}
    assignments: dict[str, str] = {}
    for group_id, group_size, group_counts in groups:
        costs = []
        for split_index in range(len(names)):
            proposed_size = sizes.copy()
            proposed_size[split_index] += group_size
            size_error = np.square((proposed_size - target_size) / np.maximum(target_size, 1)).sum()
            class_error = 0.0
            for label, count in group_counts.items():
                proposed = class_counts[label].copy()
                proposed[split_index] += count
                class_error += np.square(
                    (proposed - target_class[label]) / np.maximum(target_class[label], 1)
                ).sum()
            costs.append(size_error + 2.0 * class_error)
        chosen = int(np.argmin(costs))
        assignments[group_id] = names[chosen]
        sizes[chosen] += group_size
        for label, count in group_counts.items():
            class_counts[label][chosen] += count
    result = frame.copy()
    result["split"] = result["duplicate_group"].astype(str).map(assignments)
    return result


def make_standard_split(
    manifest: pd.DataFrame,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> pd.DataFrame:
    """Create the duplicate-aware, state-stratified standard split."""
    return _assign_groups(manifest, ratios, ("train", "val", "test"), seed)


def choose_held_out_objects(
    manifest: pd.DataFrame,
    min_objects: int = 3,
    min_fraction: float = 0.15,
    seed: int = 42,
) -> list[str]:
    """Choose held-out foods before model training using frequency-stratified sampling."""
    labelled = manifest[manifest["object"].fillna("").str.len() > 0]
    counts = labelled["object"].value_counts()
    if len(counts) < min_objects + 1:
        raise ValueError(f"Need at least {min_objects + 1} labelled object types")
    rng = np.random.default_rng(seed)
    ordered = counts.rename_axis("object").reset_index(name="count")
    ordered["frequency_bin"] = pd.qcut(
        ordered["count"].rank(method="first"), q=min(3, len(ordered)), labels=False
    )
    candidates: list[str] = []
    for _, bucket in ordered.groupby("frequency_bin", sort=True):
        values = bucket["object"].tolist()
        rng.shuffle(values)
        candidates.extend(values)
    held_out: list[str] = []
    selected_count = 0
    target = int(np.ceil(min_fraction * len(labelled)))
    for object_name in candidates:
        if len(held_out) >= min_objects and selected_count >= target:
            break
        held_out.append(object_name)
        selected_count += int(counts[object_name])
    if len(held_out) == len(counts):
        held_out.pop()
    return sorted(held_out)


def make_unseen_object_split(
    manifest: pd.DataFrame,
    held_out_objects: list[str],
    seed: int = 42,
) -> pd.DataFrame:
    """Create S2: held-out objects in test, other labelled objects in train/validation."""
    labelled = manifest[manifest["object"].fillna("").str.len() > 0].copy()
    held_out_mask = labelled["object"].isin(held_out_objects)
    group_has_test = held_out_mask.groupby(labelled["duplicate_group"]).any()
    group_has_development = (~held_out_mask).groupby(labelled["duplicate_group"]).any()
    conflicting_groups = set(group_has_test[group_has_test & group_has_development].index)
    # A near-duplicate group with conflicting object annotations can satisfy either the
    # object-isolation rule or the duplicate-isolation rule, but not both. Exclude it from
    # S2 and keep it in S1, where object identity is not a split boundary.
    eligible = labelled[~labelled["duplicate_group"].isin(conflicting_groups)]
    test = eligible[eligible["object"].isin(held_out_objects)].copy()
    development = eligible[~eligible["object"].isin(held_out_objects)].copy()
    if test.empty or development.empty:
        raise ValueError("Unseen-object split requires non-empty development and test sets")
    development = _assign_groups(development, (0.85, 0.15), ("train", "val"), seed)
    test["split"] = "test"
    return pd.concat([development, test], ignore_index=True)


def validate_split(frame: pd.DataFrame) -> None:
    """Raise when an image or duplicate group occurs in more than one split."""
    if frame["image_id"].duplicated().any():
        raise ValueError("An image appears more than once")
    leakage = frame.groupby("duplicate_group")["split"].nunique()
    if (leakage > 1).any():
        raise ValueError("A duplicate group crosses split boundaries")


def write_splits(manifest: pd.DataFrame, output_dir: str | Path, config: dict) -> None:
    """Create, validate, and persist both frozen split definitions."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    data_config = config["data"]
    ratios = tuple(float(value) for value in data_config["standard_ratios"])
    standard = make_standard_split(manifest, ratios, int(config["project"]["seed"]))
    validate_split(standard)
    standard.to_csv(output / "standard.csv", index=False)
    if "unseen_object" in data_config.get("enabled_splits", ["standard", "unseen_object"]):
        held_out = choose_held_out_objects(
            manifest,
            int(data_config["unseen_min_objects"]),
            float(data_config["unseen_min_fraction"]),
            int(config["project"]["seed"]),
        )
        unseen = make_unseen_object_split(manifest, held_out, int(config["project"]["seed"]))
        validate_split(unseen)
        unseen.to_csv(output / "unseen_object.csv", index=False)
        (output / "held_out_objects.txt").write_text(
            "\n".join(held_out) + "\n", encoding="utf-8"
        )

