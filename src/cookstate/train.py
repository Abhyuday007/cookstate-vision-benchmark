from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from .metrics import bootstrap_macro_f1, classification_metrics
from .utils import seed_everything, write_json


def train_probe(config: dict, model_key: str, split_name: str, seed: int) -> Path:
    """Select C on validation only, refit a class-weighted linear probe, and test once."""
    seed_everything(seed)
    cache = np.load(f"data/features/{model_key}_{split_name}.npz")
    features, targets, splits = cache["features"], cache["labels"], cache["splits"]
    image_ids = cache["image_ids"]
    train_mask, val_mask, test_mask = splits == "train", splits == "val", splits == "test"
    best_c, best_score = None, -1.0
    for c_value in config["training"]["probe_c"]:
        candidate = LogisticRegression(
            C=float(c_value), class_weight="balanced", max_iter=2000, random_state=seed
        )
        candidate.fit(features[train_mask], targets[train_mask])
        score = f1_score(targets[val_mask], candidate.predict(features[val_mask]), average="macro")
        if score > best_score:
            best_c, best_score = float(c_value), float(score)
    model = LogisticRegression(C=best_c, class_weight="balanced", max_iter=2000, random_state=seed)
    model.fit(features[train_mask], targets[train_mask])
    predictions = model.predict(features[test_mask])
    metrics = classification_metrics(targets[test_mask], predictions, config["project"]["states"])
    metrics.update(
        {
            "model": model_key,
            "split": split_name,
            "seed": seed,
            "selected_c": best_c,
            "validation_macro_f1": best_score,
            "macro_f1_95_ci": bootstrap_macro_f1(
                targets[test_mask],
                predictions,
                len(config["project"]["states"]),
                int(config["evaluation"]["bootstrap_resamples"]),
                float(config["evaluation"]["confidence"]),
            ),
        }
    )
    destination = Path("models") / f"{model_key}_{split_name}_seed{seed}.joblib"
    joblib.dump(model, destination)
    import pandas as pd

    pd.DataFrame(
        {
            "image_id": image_ids[test_mask],
            "target": targets[test_mask],
            "prediction": predictions,
        }
    ).to_csv(Path("results") / f"{model_key}_{split_name}_seed{seed}_predictions.csv", index=False)
    write_json(Path("results") / f"{model_key}_{split_name}_seed{seed}.json", metrics)
    return destination


def majority_baseline(config: dict, split_name: str) -> dict:
    """Evaluate a majority-class baseline without looking at test labels during fitting."""
    import pandas as pd

    frame = pd.read_csv(f"data/splits/{split_name}.csv")
    labels = config["project"]["states"]
    mapping = {label: index for index, label in enumerate(labels)}
    train = frame[frame["split"] == "train"]
    test = frame[frame["split"] == "test"]
    majority = train["state"].value_counts().index[0]
    targets = test["state"].map(mapping).to_numpy()
    predictions = np.full(len(test), mapping[majority])
    result = classification_metrics(targets, predictions, labels)
    result.update({"model": "majority", "split": split_name, "majority_class": majority})
    write_json(Path("results") / f"majority_{split_name}.json", result)
    return result


def train_finetune(config: dict, model_key: str, split_name: str, seed: int) -> Path:
    """Fine-tune a supervised CNN with class weights and validation early stopping."""
    import pandas as pd
    import torch
    from sklearn.metrics import f1_score
    from torch import nn
    from torch.utils.data import DataLoader
    from torchvision import transforms

    from .datasets import StateImageDataset
    from .models import create_timm_model

    seed_everything(seed)
    labels = config["project"]["states"]
    training = config["training"]
    model_config = config["models"][model_key]
    image_size = int(training["image_size"])
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.1, 0.1, 0.1, 0.05),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    frame = pd.read_csv(f"data/splits/{split_name}.csv", dtype={"image_id": str})
    subsets = {name: frame[frame["split"] == name] for name in ("train", "val", "test")}
    loaders = {
        name: DataLoader(
            StateImageDataset(
                subset,
                config["data"]["image_root"],
                train_transform if name == "train" else eval_transform,
                labels,
            ),
            batch_size=int(training["batch_size"]),
            shuffle=name == "train",
        )
        for name, subset in subsets.items()
    }
    counts = subsets["train"]["state"].value_counts()
    class_weights = torch.tensor(
        [
            len(subsets["train"]) / (len(labels) * max(int(counts.get(label, 0)), 1))
            for label in labels
        ],
        dtype=torch.float32,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    best_model, best_score, best_grid = None, -1.0, None
    for learning_rate in training["learning_rates"]:
        for weight_decay in training["weight_decays"]:
            model = create_timm_model(
                model_config["model_name"], len(labels), bool(model_config.get("pretrained", True))
            ).to(device)
            loss_function = nn.CrossEntropyLoss(weight=class_weights.to(device))
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay)
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=int(training["max_epochs"])
            )
            stale_epochs = 0
            for _ in range(int(training["max_epochs"])):
                model.train()
                for inputs, targets, _ in loaders["train"]:
                    optimizer.zero_grad(set_to_none=True)
                    loss = loss_function(model(inputs.to(device)), targets.to(device))
                    loss.backward()
                    optimizer.step()
                scheduler.step()
                model.eval()
                truth, predicted = [], []
                with torch.inference_mode():
                    for inputs, targets, _ in loaders["val"]:
                        predicted.extend(model(inputs.to(device)).argmax(1).cpu().tolist())
                        truth.extend(targets.tolist())
                score = f1_score(
                    truth,
                    predicted,
                    labels=list(range(len(labels))),
                    average="macro",
                    zero_division=0,
                )
                if score > best_score:
                    best_score = float(score)
                    best_model = {
                        key: value.detach().cpu() for key, value in model.state_dict().items()
                    }
                    best_grid = {
                        "learning_rate": float(learning_rate),
                        "weight_decay": float(weight_decay),
                    }
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                if stale_epochs >= int(training["early_stopping_patience"]):
                    break
    model = create_timm_model(
        model_config["model_name"], len(labels), bool(model_config.get("pretrained", True))
    ).to(device)
    model.load_state_dict(best_model)
    model.eval()
    truth, predicted, image_ids = [], [], []
    with torch.inference_mode():
        for inputs, targets, identifiers in loaders["test"]:
            predicted.extend(model(inputs.to(device)).argmax(1).cpu().tolist())
            truth.extend(targets.tolist())
            image_ids.extend(identifiers)
    truth_array, prediction_array = np.asarray(truth), np.asarray(predicted)
    result = classification_metrics(truth_array, prediction_array, labels)
    result.update(
        {
            "model": model_key,
            "split": split_name,
            "seed": seed,
            "selected_hyperparameters": best_grid,
            "validation_macro_f1": best_score,
            "class_weights": dict(zip(labels, class_weights.tolist(), strict=True)),
            "macro_f1_95_ci": bootstrap_macro_f1(
                truth_array,
                prediction_array,
                len(labels),
                int(config["evaluation"]["bootstrap_resamples"]),
                float(config["evaluation"]["confidence"]),
            ),
        }
    )
    destination = Path("models") / f"{model_key}_{split_name}_seed{seed}.pt"
    torch.save(
        {"state_dict": best_model, "labels": labels, "model_name": model_config["model_name"]},
        destination,
    )
    pd.DataFrame({"image_id": image_ids, "target": truth, "prediction": predicted}).to_csv(
        Path("results") / f"{model_key}_{split_name}_seed{seed}_predictions.csv", index=False
    )
    write_json(Path("results") / f"{model_key}_{split_name}_seed{seed}.json", result)
    return destination
