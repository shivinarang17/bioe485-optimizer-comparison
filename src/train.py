"""Run one reproducible optimizer experiment and save metrics/plots."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from src.dataset import ChestXrayDataset
from src.model import SmallChestXrayCNN


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_optimizer(name, parameters, learning_rate, weight_decay, momentum=0.9):
    name = name.lower()
    if name == "sgd":
        return torch.optim.SGD(parameters, lr=learning_rate, weight_decay=weight_decay)
    if name in {"momentum", "sgd_momentum", "momentum sgd"}:
        return torch.optim.SGD(parameters, lr=learning_rate, momentum=momentum, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(parameters, lr=learning_rate, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer: {name}")


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def classification_metrics(labels, probabilities, threshold=0.5):
    labels = np.asarray(labels).astype(int)
    probabilities = np.asarray(probabilities)
    predictions = (probabilities >= threshold).astype(int)
    result = {"auroc": np.nan, "auprc": np.nan, "f1": f1_score(labels, predictions, zero_division=0), "sensitivity": np.nan, "specificity": np.nan}
    if len(np.unique(labels)) == 2:
        result["auroc"] = roc_auc_score(labels, probabilities)
        result["auprc"] = average_precision_score(labels, probabilities)
        tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
        result["sensitivity"] = tp / (tp + fn) if tp + fn else np.nan
        result["specificity"] = tn / (tn + fp) if tn + fp else np.nan
    return result


def collect_predictions(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    labels, probabilities = [], []
    with torch.no_grad():
        for images, batch_labels in loader:
            images = images.to(device)
            batch_labels = batch_labels.float().to(device)
            logits = model(images)
            total_loss += criterion(logits, batch_labels).item() * len(batch_labels)
            probabilities.extend(torch.sigmoid(logits).cpu().numpy())
            labels.extend(batch_labels.cpu().numpy())
    return total_loss / len(loader.dataset), np.asarray(labels), np.asarray(probabilities)


def choose_threshold(labels, probabilities):
    if len(np.unique(labels)) < 2:
        return 0.5
    thresholds = np.linspace(0.05, 0.95, 19)
    scores = [f1_score(labels, probabilities >= threshold, zero_division=0) for threshold in thresholds]
    return float(thresholds[int(np.argmax(scores))])


def train_run(config: dict, run_dir: str | Path, overrides: dict | None = None) -> dict:
    settings = dict(config)
    settings.update(overrides or {})
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(settings, indent=2))
    seed = int(settings["seed"])
    seed_everything(seed)
    device = resolve_device(settings.get("device", "auto"))

    train_set = ChestXrayDataset(settings["split_csv"], settings["image_root"], "train", settings["image_size"])
    val_set = ChestXrayDataset(settings["split_csv"], settings["image_root"], "val", settings["image_size"])
    test_set = ChestXrayDataset(settings["split_csv"], settings["image_root"], "test", settings["image_size"])
    loaders = {
        "train": DataLoader(train_set, batch_size=settings["batch_size"], shuffle=True, num_workers=settings["num_workers"]),
        "val": DataLoader(val_set, batch_size=settings["batch_size"], shuffle=False, num_workers=settings["num_workers"]),
        "test": DataLoader(test_set, batch_size=settings["batch_size"], shuffle=False, num_workers=settings["num_workers"]),
    }

    model = SmallChestXrayCNN().to(device)
    train_labels = train_set.frame["label"].to_numpy()
    pos_weight = None
    if settings.get("class_weighted", False):
        positives = max(int(train_labels.sum()), 1)
        negatives = max(len(train_labels) - positives, 1)
        pos_weight = torch.tensor([negatives / positives], dtype=torch.float32, device=device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = make_optimizer(settings["optimizer"], model.parameters(), settings["learning_rate"], settings["weight_decay"], settings["momentum"])

    rows = []
    start = time.perf_counter()
    threshold = 0.5
    best_score = -np.inf
    best_epoch = 0
    best_threshold = threshold
    best_state = None
    for epoch in range(1, int(settings["epochs"]) + 1):
        model.train()
        train_loss = 0.0
        for images, labels in loaders["train"]:
            images, labels = images.to(device), labels.float().to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(labels)

        val_loss, val_labels, val_probabilities = collect_predictions(model, loaders["val"], criterion, device)
        threshold = choose_threshold(val_labels, val_probabilities)
        metrics = classification_metrics(val_labels, val_probabilities, threshold)
        selection_score = metrics["auprc"] if np.isfinite(metrics["auprc"]) else metrics["auroc"]
        is_best = bool(np.isfinite(selection_score) and selection_score > best_score)
        if is_best:
            best_score = float(selection_score)
            best_epoch = epoch
            best_threshold = threshold
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        rows.append({"epoch": epoch, "train_loss": train_loss / len(train_set), "val_loss": val_loss, "threshold": threshold, "selection_score": selection_score, "is_best": is_best, **{f"val_{key}": value for key, value in metrics.items()}})
        print(
            f"Epoch {epoch}/{int(settings['epochs'])}: "
            f"train_loss={train_loss / len(train_set):.4f}, "
            f"val_auprc={metrics['auprc']:.4f}, "
            f"val_auroc={metrics['auroc']:.4f}",
            flush=True,
        )

    elapsed = time.perf_counter() - start
    if best_state is None:
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        best_epoch = int(settings["epochs"])
    model.load_state_dict(best_state)
    model.to(device)
    test_loss, test_labels, test_probabilities = collect_predictions(model, loaders["test"], criterion, device)
    test_metrics = classification_metrics(test_labels, test_probabilities, best_threshold)
    history = pd.DataFrame(rows)
    history.to_csv(run_dir / "metrics.csv", index=False)
    torch.save(model.state_dict(), run_dir / "model.pt")

    best = history.loc[history["epoch"] == best_epoch].iloc[0].to_dict()
    summary = {
        "optimizer": settings["optimizer"], "learning_rate": settings["learning_rate"], "class_weighted": bool(settings.get("class_weighted", False)), "seed": seed,
        "epochs": settings["epochs"], "best_epoch": best_epoch, "selection_metric": "val_auprc", "runtime_seconds": elapsed,
        "best_train_loss": best["train_loss"], "best_val_loss": best["val_loss"], "val_auroc": best["val_auroc"], "val_auprc": best["val_auprc"],
        "test_loss": test_loss, "test_auroc": test_metrics["auroc"],
        "test_auprc": test_metrics["auprc"], "test_f1": test_metrics["f1"], "test_sensitivity": test_metrics["sensitivity"],
        "test_specificity": test_metrics["specificity"], "threshold": best_threshold,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=True))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history["epoch"], history["train_loss"], marker="o", label="train")
    axes[0].plot(history["epoch"], history["val_loss"], marker="o", label="validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="BCE loss")
    axes[0].legend()
    axes[1].plot(history["epoch"], history["val_auroc"], marker="o", label="AUROC")
    axes[1].plot(history["epoch"], history["val_auprc"], marker="o", label="AUPRC")
    axes[1].set(title="Validation metrics", xlabel="Epoch", ylabel="Score")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    fig.suptitle(f"{settings['optimizer']} | lr={settings['learning_rate']} | weighted={settings.get('class_weighted', False)} | seed={seed}")
    fig.tight_layout()
    fig.savefig(run_dir / "training_curves.png", dpi=150)
    plt.close(fig)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--optimizer")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--class-weighted", action="store_true")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    overrides = {key: value for key, value in {"optimizer": args.optimizer, "learning_rate": args.learning_rate, "seed": args.seed}.items() if value is not None}
    if args.class_weighted:
        overrides["class_weighted"] = True
    print(json.dumps(train_run(config, args.run_dir, overrides), indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
