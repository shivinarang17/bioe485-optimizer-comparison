"""Run a configured experiment matrix and create aggregate outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.train import train_run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", required=True)
    args = parser.parse_args()
    matrix = json.loads(Path(args.matrix).read_text())
    config = json.loads(Path(matrix["base_config"]).read_text())
    results_dir = Path(matrix["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    run_number = 0
    for optimizer in matrix["optimizers"]:
        for learning_rate in matrix["learning_rates"]:
            for class_weighted in matrix["class_weighted"]:
                for seed in matrix["seeds"]:
                    run_number += 1
                    weighted_tag = "weighted" if class_weighted else "unweighted"
                    name = f"{run_number:02d}_{optimizer}_lr{learning_rate:g}_{weighted_tag}_seed{seed}"
                    print(f"[{run_number}] {name}", flush=True)
                    summary = train_run(
                        config,
                        results_dir / name,
                        {"optimizer": optimizer, "learning_rate": learning_rate, "class_weighted": class_weighted, "seed": seed},
                    )
                    summary["run_name"] = name
                    summaries.append(summary)

    summary_frame = pd.DataFrame(summaries)
    summary_frame.to_csv(results_dir / "summary.csv", index=False)
    (results_dir / "matrix.json").write_text(json.dumps(matrix, indent=2))

    grouped = summary_frame.copy()
    grouped["condition"] = grouped.apply(
        lambda row: f"{row['optimizer']} | lr={row['learning_rate']} | {'weighted' if row['class_weighted'] else 'unweighted'}", axis=1
    )
    aggregate = grouped.groupby("condition", as_index=False).agg(
        val_auroc_mean=("val_auroc", "mean"), val_auroc_std=("val_auroc", "std"),
        val_auprc_mean=("val_auprc", "mean"), val_auprc_std=("val_auprc", "std"),
        test_auroc_mean=("test_auroc", "mean"), test_auroc_std=("test_auroc", "std"),
        test_auprc_mean=("test_auprc", "mean"), test_auprc_std=("test_auprc", "std"),
        runtime_mean=("runtime_seconds", "mean"), runtime_std=("runtime_seconds", "std"),
    )
    aggregate.to_csv(results_dir / "aggregate_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    x = np.arange(len(aggregate))
    axes[0].bar(x - 0.18, aggregate["val_auroc_mean"], yerr=aggregate["val_auroc_std"].fillna(0), width=0.36, capsize=3, label="Validation AUROC")
    axes[0].bar(x + 0.18, aggregate["test_auroc_mean"], yerr=aggregate["test_auroc_std"].fillna(0), width=0.36, capsize=3, label="Test AUROC")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Mean AUROC by condition")
    axes[0].set_xticks(x, aggregate["condition"], rotation=75, ha="right")
    axes[0].legend()
    axes[1].bar(x, aggregate["runtime_mean"], yerr=aggregate["runtime_std"].fillna(0), capsize=3)
    axes[1].set_ylabel("Seconds")
    axes[1].set_title("Mean runtime by condition")
    axes[1].set_xticks(x, aggregate["condition"], rotation=75, ha="right")
    fig.tight_layout()
    fig.savefig(results_dir / "aggregate_results.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Completed {len(summary_frame)} runs. Results: {results_dir}")


if __name__ == "__main__":
    main()
