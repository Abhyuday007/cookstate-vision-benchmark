from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path("results")
FIGURES = RESULTS / "figures"


def load_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    summary = load_json("summary.json")
    quantization = load_json("quantization.json")

    experiments = summary["experiments"]
    labels = [
        row["model"].replace("resnet50", "ResNet-18").replace("dinov2", "DINOv2").upper()
        for row in experiments
    ]
    macro_f1 = [row["macro_f1_mean"] for row in experiments]
    accuracy = [row["accuracy_mean"] for row in experiments]

    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(labels))
    width = 0.36
    axis.bar(x - width / 2, accuracy, width, label="Accuracy", color="#2a6f97")
    axis.bar(x + width / 2, macro_f1, width, label="Macro-F1", color="#f4a261")
    axis.set_xticks(x, labels)
    axis.set_ylim(0, 0.7)
    axis.set_ylabel("Score")
    axis.set_title("USF official sample benchmark (N=141, test N=22)")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(FIGURES / "sample_model_comparison.png", dpi=180)
    plt.close(figure)

    formats = ["ONNX FP32", "Static INT8", "Dynamic INT8"]
    sizes = [86.715443, 22.400748, quantization["dynamic_int8_size_mb"]]
    f1_scores = [
        quantization["fp32_macro_f1"],
        quantization["int8_macro_f1"],
        quantization["dynamic_int8_macro_f1"],
    ]
    latency_files = [
        "benchmark_fp32_threads1.json",
        "benchmark_int8_threads1.json",
        "benchmark_dynamic_int8_threads1.json",
    ]
    latency = [
        float(np.median([item["median_ms"] for item in load_json(name)["measurements"]]))
        for name in latency_files
    ]
    report = {
        "dataset": "USF official sample_dataset2.0.zip",
        "images": 141,
        "classes": 11,
        "test_images": 22,
        "models": experiments,
        "deployment": [
            {"format": name, "size_mb": size, "macro_f1": score, "median_ms_1_thread": time}
            for name, size, score, time in zip(formats, sizes, f1_scores, latency, strict=True)
        ],
        "limitations": [
            "Official public archive is a sample, not the full 9,309-image dataset.",
            "Only 22 test images; confidence intervals are wide.",
            "No object labels; unseen-food evaluation is impossible on this sample.",
        ],
    }
    (RESULTS / "sample_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    figure, left = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(formats))
    left.bar(x, latency, color=["#6c757d", "#e76f51", "#2a9d8f"])
    left.set_xticks(x, formats)
    left.set_ylabel("Median CPU latency, ms/image (1 thread)")
    left.set_title("DINOv2 ONNX deployment trade-off")
    right = left.twinx()
    right.plot(x, sizes, color="#264653", marker="o", linewidth=2)
    right.set_ylabel("Model size (MB)")
    left.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(FIGURES / "sample_deployment_tradeoff.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
