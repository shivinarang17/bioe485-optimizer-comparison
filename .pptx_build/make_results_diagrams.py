#!/usr/bin/env python3
"""Create standalone presentation figures from completed training runs."""

from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "presentation_figures"
OUT.mkdir(parents=True, exist_ok=True)

COLORS = {"adam": "#2474B5", "sgd": "#E07A22", "momentum": "#3B9B62"}
OPTIMIZER_ORDER = ["adam", "sgd", "momentum"]
LR_ORDER = ["0.001", "0.01"]
WEIGHT_ORDER = [False, True]
VAL_PREVALENCE = 0.3363
TEST_PREVALENCE = 0.3446


def parse_run(path: Path):
    match = re.match(
        r"(adam|sgd|momentum)_lr(0\.001|0\.01)_(unweighted|weighted)_seed485_50epochs",
        path.name,
    )
    if not match:
        return None
    optimizer, lr, weighting = match.groups()
    return {
        "path": path,
        "optimizer": optimizer,
        "lr": lr,
        "weighted": weighting == "weighted",
        "label": f"lr={lr}, {'weighted' if weighting == 'weighted' else 'unweighted'}",
        "short": f"{optimizer.title()} {lr} {'W' if weighting == 'weighted' else 'U'}",
    }


def completed_runs():
    runs = []
    for metrics in sorted(RESULTS.glob("*_seed485_50epochs/metrics.csv")):
        run = parse_run(metrics.parent)
        if run is None:
            continue
        run["metrics"] = pd.read_csv(metrics)
        summary = metrics.parent / "summary.json"
        if summary.exists():
            run["summary"] = pd.read_json(summary, typ="series")
        runs.append(run)
    return runs


def convergence_plot(runs):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.3), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.18, top=0.80, wspace=0.08)

    for ax, optimizer in zip(axes, OPTIMIZER_ORDER):
        selected = [r for r in runs if r["optimizer"] == optimizer]
        selected.sort(key=lambda r: (LR_ORDER.index(r["lr"]), WEIGHT_ORDER.index(r["weighted"])))
        for run in selected:
            df = run["metrics"]
            marker = "o" if run["lr"] == "0.001" else "^"
            ax.plot(
                df["epoch"], df["val_auprc"],
                color=COLORS[optimizer],
                linestyle="--" if run["weighted"] else "-",
                marker=marker,
                markevery=5,
                markersize=4.5,
                linewidth=1.8,
                alpha=0.95,
                label=run["label"],
            )
        ax.axhline(VAL_PREVALENCE, color="#777777", linestyle=":", linewidth=1.4)
        ax.set_title(optimizer.title(), fontsize=14, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_xlim(1, 50)
        ax.set_ylim(0.30, 0.66)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        if optimizer == "adam":
            ax.set_ylabel("Validation AUPRC")

    fig.suptitle("Validation AUPRC versus epoch", fontsize=18, fontweight="bold")
    fig.text(
        0.5, 0.055,
        "Color = optimizer   |   solid = unweighted   |   dashed = weighted   |   circle = lr 0.001   |   triangle = lr 0.01",
        ha="center", fontsize=10,
    )
    fig.text(0.5, 0.015, f"Dotted line: validation positive-class prevalence ({VAL_PREVALENCE:.4f})", ha="center", fontsize=9, color="#666666")

    legend_handles = [
        Line2D([0], [0], color="#222222", lw=2, linestyle="-", label="Unweighted"),
        Line2D([0], [0], color="#222222", lw=2, linestyle="--", label="Weighted"),
        Line2D([0], [0], color="#222222", lw=0, marker="o", label="lr = 0.001"),
        Line2D([0], [0], color="#222222", lw=0, marker="^", label="lr = 0.01"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.875), ncol=4, frameon=False)
    output = OUT / "validation_auprc_convergence.png"
    fig.savefig(output, dpi=220, facecolor="white")
    plt.close(fig)
    return output


def optimizer_convergence_plots(runs):
    """Create one uncluttered four-color figure for each optimizer."""
    config_colors = {
        ("0.001", False): "#1F77B4",
        ("0.001", True): "#17A673",
        ("0.01", False): "#E07A22",
        ("0.01", True): "#C23B22",
    }
    outputs = []
    for optimizer in OPTIMIZER_ORDER:
        selected = [r for r in runs if r["optimizer"] == optimizer]
        if not selected:
            continue
        selected.sort(key=lambda r: (LR_ORDER.index(r["lr"]), WEIGHT_ORDER.index(r["weighted"])))
        fig, ax = plt.subplots(figsize=(8.5, 5.3))
        for run in selected:
            df = run["metrics"]
            ax.plot(
                df["epoch"], df["val_auprc"],
                color=config_colors[(run["lr"], run["weighted"])],
                linewidth=2.5,
                label=run["label"],
            )
        display_name = "SGD" if optimizer == "sgd" else optimizer.title()
        ax.set_title(f"{display_name} optimizer: validation AUPRC", fontsize=18, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=12)
        ax.set_ylabel("Validation AUPRC", fontsize=12)
        ax.set_xlim(1, 50)
        ax.set_ylim(0.30, 0.66)
        ax.grid(axis="both", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="best", frameon=False, fontsize=10)
        fig.tight_layout()
        output = OUT / f"{optimizer}_validation_auprc.png"
        fig.savefig(output, dpi=220, facecolor="white", bbox_inches="tight")
        plt.close(fig)
        outputs.append(output)
    return outputs


def performance_plot(runs):
    records = []
    for run in runs:
        summary = run.get("summary")
        if summary is None:
            continue
        records.append({
            "label": run["short"],
            "optimizer": run["optimizer"],
            "test_auroc": float(summary["test_auroc"]),
            "test_auprc": float(summary["test_auprc"]),
        })
    records.sort(key=lambda x: x["test_auprc"])
    labels = [r["label"] for r in records]
    y = np.arange(len(records))
    height = 0.36
    fig, ax = plt.subplots(figsize=(11.5, max(5.5, 0.55 * len(records) + 1.8)))
    ax.barh(y - height / 2, [r["test_auroc"] for r in records], height, label="Test AUROC", color="#13294B")
    ax.barh(y + height / 2, [r["test_auprc"] for r in records], height, label="Test AUPRC", color="#E84A27")
    ax.axvline(TEST_PREVALENCE, color="#777777", linestyle=":", linewidth=1.4, label=f"Test AUPRC baseline ({TEST_PREVALENCE:.3f})")
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 0.82)
    ax.set_xlabel("Score")
    ax.set_title("Held-out test performance by experiment", fontsize=18, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    for tick, record in zip(ax.get_yticklabels(), records):
        if record["optimizer"] == "adam":
            tick.set_color(COLORS["adam"])
        elif record["optimizer"] == "sgd":
            tick.set_color(COLORS["sgd"])
        else:
            tick.set_color(COLORS["momentum"])
    fig.tight_layout()
    output = OUT / "test_performance_comparison.png"
    fig.savefig(output, dpi=220, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return output


def main():
    runs = completed_runs()
    if not runs:
        raise SystemExit("No completed metrics.csv files found.")
    outputs = optimizer_convergence_plots(runs) + [performance_plot(runs)]
    print(f"Included {len(runs)} completed runs:")
    for run in runs:
        print(f"  {run['short']}")
    print("Created:")
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
