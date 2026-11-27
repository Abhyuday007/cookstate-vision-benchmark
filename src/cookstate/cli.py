from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from .config import load_config


def _prepare(config: dict) -> None:
    from .data import prepare_manifest
    from .splits import write_splits

    manifest = prepare_manifest(
        config["data"]["metadata_csv"],
        config["data"]["image_root"],
        config["data"]["manifest_csv"],
        config["project"]["states"],
        int(config["data"]["duplicate_hamming_threshold"]),
    )
    write_splits(manifest, "data/splits", config)


def _features(config: dict) -> None:
    from .features import extract_features

    for key, model in config["models"].items():
        if model["regime"] == "probe":
            for split_name in config["data"].get(
                "enabled_splits", ["standard", "unseen_object"]
            ):
                extract_features(config, key, split_name)


def _train(config: dict) -> None:
    from .train import majority_baseline, train_finetune, train_probe

    for split_name in config["data"].get("enabled_splits", ["standard", "unseen_object"]):
        majority_baseline(config, split_name)
        for key, model in config["models"].items():
            for seed in config["training"]["seeds"]:
                if model["regime"] == "probe":
                    train_probe(config, key, split_name, int(seed))
                elif model["regime"] == "finetune":
                    train_finetune(config, key, split_name, int(seed))


def _train_probes(config: dict) -> None:
    from .train import train_probe

    for split_name in config["data"].get("enabled_splits", ["standard", "unseen_object"]):
        for key, model in config["models"].items():
            if model["regime"] != "probe":
                continue
            for seed in config["training"]["seeds"]:
                train_probe(config, key, split_name, int(seed))


def _evaluate(_: dict) -> None:
    from .eval import aggregate_results

    aggregate_results()


def _clean_generated(_: dict) -> None:
    patterns = [
        "data/features/*.npz",
        "models/*.pt",
        "models/*.joblib",
        "models/*.onnx",
        "results/*.json",
        "results/*_predictions.csv",
    ]
    for pattern in patterns:
        for path in Path().glob(pattern):
            path.unlink()


def _selected_run() -> dict:
    runs = []
    for path in Path("results").glob("*_standard_seed*.json"):
        with path.open(encoding="utf-8") as handle:
            run = json.load(handle)
        run["result_path"] = str(path)
        runs.append(run)
    if not runs:
        raise SystemExit("No trained S1 runs exist. Run 'make train' first.")
    by_model: dict[str, list[dict]] = {}
    for run in runs:
        by_model.setdefault(run["model"], []).append(run)
    winning_model = max(
        by_model,
        key=lambda model: sum(run["validation_macro_f1"] for run in by_model[model])
        / len(by_model[model]),
    )
    return max(by_model[winning_model], key=lambda run: run["validation_macro_f1"])


def _deployment_inputs(config: dict, transform):
    import numpy as np
    import pandas as pd
    from PIL import Image

    frame = pd.read_csv("data/splits/standard.csv", dtype={"image_id": str})
    labels = config["project"]["states"]
    mapping = {label: index for index, label in enumerate(labels)}
    root = Path(config["data"]["image_root"])

    def load(partition: str, limit: int):
        subset = frame[frame["split"] == partition].sort_values("image_id").head(limit)
        tensors = []
        for relative_path in subset["path"]:
            with Image.open(root / relative_path) as image:
                tensors.append(transform(image.convert("RGB")).numpy())
        return np.asarray(tensors, dtype=np.float32), subset["state"].map(mapping).to_numpy()

    calibration, _ = load("train", int(config["export"]["calibration_size"]))
    equivalence, targets = load("test", int(config["export"]["sample_size"]))
    return calibration, equivalence, targets


def _export(config: dict) -> None:
    import joblib
    import numpy as np
    import torch
    from sklearn.metrics import accuracy_score, f1_score
    from torchvision import transforms

    from .export import (
        ProbeClassifier,
        compare_model_onnx,
        export_model,
        onnx_predictions,
        quantize_dynamic_int8,
        quantize_int8,
        save_export_report,
    )
    from .models import create_clip_model, create_timm_model
    from .utils import write_json

    run = _selected_run()
    model_key = run["model"]
    seed = int(run["seed"])
    model_config = config["models"][model_key]
    labels = config["project"]["states"]
    if model_config["regime"] == "finetune":
        checkpoint = torch.load(
            f"models/{model_key}_standard_seed{seed}.pt", map_location="cpu", weights_only=True
        )
        model = create_timm_model(checkpoint["model_name"], len(labels), False)
        model.load_state_dict(checkpoint["state_dict"])
        transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(int(config["training"]["image_size"])),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
    else:
        head = joblib.load(f"models/{model_key}_standard_seed{seed}.joblib")
        if model_key == "clip":
            encoder, transform, _ = create_clip_model(
                model_config["model_name"], model_config["pretrained_tag"]
            )
        else:
            encoder = create_timm_model(
                model_config["model_name"],
                0,
                True,
                features_only=True,
                image_size=int(config["training"]["image_size"]),
            )
            transform = transforms.Compose(
                [
                    transforms.Resize(256),
                    transforms.CenterCrop(int(config["training"]["image_size"])),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
        model = ProbeClassifier(encoder, head.coef_, head.intercept_)
    calibration, samples, targets = _deployment_inputs(config, transform)
    fp32_path = Path("models") / f"{model_key}_fp32.onnx"
    int8_path = Path("models") / f"{model_key}_int8.onnx"
    dynamic_int8_path = Path("models") / f"{model_key}_dynamic_int8.onnx"
    export_model(
        model,
        fp32_path,
        int(config["training"]["image_size"]),
        int(config["export"]["opset"]),
    )
    difference = compare_model_onnx(model, fp32_path, samples)
    threshold = float(config["export"]["max_logit_difference"])
    if difference > threshold:
        raise RuntimeError(f"PyTorch/ONNX logit difference {difference:.6g} exceeds {threshold}")
    quantize_int8(fp32_path, int8_path, [item[None, ...] for item in calibration])
    quantize_dynamic_int8(fp32_path, dynamic_int8_path)
    fp32_predictions = onnx_predictions(fp32_path, samples)
    int8_predictions = onnx_predictions(int8_path, samples)
    dynamic_int8_predictions = onnx_predictions(dynamic_int8_path, samples)
    save_export_report("results/export.json", fp32_path, int8_path, difference, threshold)
    write_json(
        "results/quantization.json",
        {
            "selected_model": model_key,
            "selected_seed": seed,
            "selection_rule": "highest mean S1 validation macro-F1; best seed exported",
            "evaluation_sample_count": len(targets),
            "fp32_accuracy": float(accuracy_score(targets, fp32_predictions)),
            "int8_accuracy": float(accuracy_score(targets, int8_predictions)),
            "fp32_macro_f1": float(f1_score(targets, fp32_predictions, average="macro")),
            "int8_macro_f1": float(f1_score(targets, int8_predictions, average="macro")),
            "top1_agreement": float(np.mean(fp32_predictions == int8_predictions)),
            "dynamic_int8_size_mb": dynamic_int8_path.stat().st_size / 1_000_000,
            "dynamic_int8_accuracy": float(accuracy_score(targets, dynamic_int8_predictions)),
            "dynamic_int8_macro_f1": float(
                f1_score(targets, dynamic_int8_predictions, average="macro")
            ),
            "dynamic_int8_top1_agreement": float(
                np.mean(fp32_predictions == dynamic_int8_predictions)
            ),
        },
    )


def _benchmark(config: dict) -> None:
    import numpy as np

    from .bench import benchmark_onnx, save_benchmark

    run = _selected_run()
    model_key = run["model"]
    sample = np.zeros(
        (1, 3, int(config["training"]["image_size"]), int(config["training"]["image_size"])),
        dtype=np.float32,
    )
    for precision in ("fp32", "int8"):
        for threads in config["benchmark"]["threads"]:
            result = benchmark_onnx(
                f"models/{model_key}_{precision}.onnx",
                sample,
                int(config["benchmark"]["warmup_runs"]),
                int(config["benchmark"]["timed_runs"]),
                int(config["benchmark"]["repeats"]),
                int(threads),
            )
            save_benchmark(f"results/benchmark_{precision}_threads{threads}.json", result)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CookState reproducible benchmark")
    subparsers = parser.add_subparsers(dest="command", required=True)
    commands = (
        "prepare",
        "features",
        "train",
        "train-probes",
        "evaluate",
        "export",
        "benchmark",
        "clean-generated",
    )
    for command in commands:
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--config", default="configs/benchmark.yaml")
    return parser


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    arguments = build_parser().parse_args()
    config = load_config(arguments.config)
    actions = {
        "prepare": _prepare,
        "features": _features,
        "train": _train,
        "train-probes": _train_probes,
        "evaluate": _evaluate,
        "export": _export,
        "benchmark": _benchmark,
        "clean-generated": _clean_generated,
    }
    actions[arguments.command](config)


if __name__ == "__main__":
    main()

