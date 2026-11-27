from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .utils import write_json


def aggregate_results(results_dir: str | Path = "results") -> dict:
    """Aggregate seed-level metric JSONs without manufacturing missing measurements."""
    root = Path(results_dir)
    grouped: dict[tuple[str, str], list[dict]] = {}
    for path in sorted(root.glob("*_seed*.json")):
        with path.open(encoding="utf-8") as handle:
            result = json.load(handle)
        grouped.setdefault((result["model"], result["split"]), []).append(result)
    summary = {"experiments": []}
    for (model, split), runs in sorted(grouped.items()):
        macro_f1 = np.asarray([run["macro_f1"] for run in runs])
        accuracy = np.asarray([run["accuracy"] for run in runs])
        summary["experiments"].append(
            {
                "model": model,
                "split": split,
                "seeds": [run["seed"] for run in runs],
                "macro_f1_mean": float(macro_f1.mean()),
                "macro_f1_std": float(macro_f1.std(ddof=1)) if len(runs) > 1 else 0.0,
                "accuracy_mean": float(accuracy.mean()),
                "accuracy_std": float(accuracy.std(ddof=1)) if len(runs) > 1 else 0.0,
            }
        )
    by_model = {}
    for row in summary["experiments"]:
        by_model.setdefault(row["model"], {})[row["split"]] = row["macro_f1_mean"]
    summary["seen_unseen_gaps"] = [
        {
            "model": model,
            "standard_macro_f1": values["standard"],
            "unseen_object_macro_f1": values["unseen_object"],
            "gap": values["standard"] - values["unseen_object"],
        }
        for model, values in sorted(by_model.items())
        if {"standard", "unseen_object"} <= values.keys()
    ]
    write_json(root / "summary.json", summary)
    return summary

