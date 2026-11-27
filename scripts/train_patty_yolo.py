from __future__ import annotations

import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    data = "configs/patty_yolo.yaml"
    model = YOLO("yolov8n.pt")
    training = model.train(
        data=data,
        epochs=20,
        imgsz=416,
        batch=8,
        device="cpu",
        workers=0,
        project="results/patty_yolo",
        name="train",
        exist_ok=True,
        seed=42,
        deterministic=True,
        patience=5,
        cache=True,
        verbose=True,
    )
    best_path = Path(training.save_dir) / "weights" / "best.pt"
    best = YOLO(best_path)
    test = best.val(
        data=data,
        split="test",
        imgsz=416,
        batch=8,
        device="cpu",
        workers=0,
        project="results/patty_yolo",
        name="test",
        exist_ok=True,
    )
    exported = best.export(format="onnx", imgsz=416, dynamic=True, simplify=False)
    report = {
        "dataset": "Patty Cooking Stage Identifier",
        "license": "CC BY 4.0",
        "train_images": 210,
        "validation_images": 51,
        "test_images": 26,
        "classes": ["CookedPatty", "CookedPatty_w-cheese", "Raw_Patty", "SaltPepper"],
        "model": "YOLOv8n",
        "epochs_requested": 20,
        "image_size": 416,
        "seed": 42,
        "test_metrics": {key: float(value) for key, value in test.results_dict.items()},
        "speed_ms_per_image": {key: float(value) for key, value in test.speed.items()},
        "best_checkpoint": str(best_path),
        "onnx_model": str(exported),
        "limitations": [
            "Class distribution is highly imbalanced.",
            "Images are nearby frames from a small number of videos.",
            "Random frame splits may overestimate generalization to new kitchens or videos.",
        ],
    }
    destination = Path("results/patty_yolo/metrics.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
