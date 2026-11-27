from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def classification_metrics(
    targets: np.ndarray, predictions: np.ndarray, labels: list[str]
) -> dict:
    """Compute the PRD's primary and secondary classification metrics."""
    indices = list(range(len(labels)))
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(
            f1_score(targets, predictions, labels=indices, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(targets, predictions, labels=indices, average="weighted", zero_division=0)
        ),
        "per_class": classification_report(
            targets,
            predictions,
            labels=indices,
            target_names=labels,
            zero_division=0,
            output_dict=True,
        ),
        "confusion_matrix_normalized": confusion_matrix(
            targets, predictions, labels=indices, normalize="true"
        ).tolist(),
    }


def bootstrap_macro_f1(
    targets: np.ndarray,
    predictions: np.ndarray,
    class_count: int,
    resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> list[float]:
    """Return the percentile confidence interval for macro-F1."""
    rng = np.random.default_rng(seed)
    indices = np.arange(len(targets))
    scores = []
    for _ in range(resamples):
        sample = rng.choice(indices, size=len(indices), replace=True)
        scores.append(
            f1_score(
                targets[sample],
                predictions[sample],
                labels=list(range(class_count)),
                average="macro",
                zero_division=0,
            )
        )
    tail = (1.0 - confidence) / 2.0
    return [float(np.quantile(scores, tail)), float(np.quantile(scores, 1.0 - tail))]


def expected_calibration_error(
    targets: np.ndarray, probabilities: np.ndarray, bins: int = 15
) -> float:
    """Compute top-label expected calibration error."""
    confidence = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = 0.0
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        mask = (confidence > left) & (confidence <= right)
        if mask.any():
            accuracy = (predictions[mask] == targets[mask]).mean()
            result += mask.mean() * abs(accuracy - confidence[mask].mean())
    return float(result)

