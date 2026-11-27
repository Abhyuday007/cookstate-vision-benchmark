from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd


def top_confusions(confusion: np.ndarray, labels: list[str], limit: int = 5) -> list[dict]:
    """Return the largest off-diagonal confusion pairs."""
    pairs = []
    for truth in range(len(labels)):
        for predicted in range(len(labels)):
            if truth != predicted:
                pairs.append(
                    {
                        "true": labels[truth],
                        "predicted": labels[predicted],
                        "count": int(confusion[truth, predicted]),
                    }
                )
    return sorted(pairs, key=lambda item: item["count"], reverse=True)[:limit]


def validate_audit_categories(values: list[str]) -> dict[str, int]:
    """Validate and count the five fixed manual label-audit categories."""
    allowed = {
        "label_error",
        "ambiguous",
        "model_error",
        "image_quality_or_occlusion",
        "other",
    }
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown audit categories: {sorted(unknown)}")
    return dict(Counter(values))


def sample_error_audit(predictions: pd.DataFrame, count: int = 100, seed: int = 42) -> pd.DataFrame:
    """Select a reproducible manual-audit sample from misclassified test images."""
    required = {"image_id", "target", "prediction"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Prediction table is missing columns: {sorted(missing)}")
    errors = predictions[predictions["target"] != predictions["prediction"]]
    if len(errors) < count:
        raise ValueError(f"Requested {count} errors, but only {len(errors)} are available")
    sample = errors.sample(n=count, random_state=seed).copy()
    sample["category"] = ""
    sample["notes"] = ""
    sample["auditor"] = ""
    return sample

