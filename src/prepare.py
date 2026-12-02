"""Create deterministic patient-disjoint splits from ChestX-ray14 metadata."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def _patient_id(image_name: str) -> str:
    """Extract the patient identifier used by ChestX-ray14 filenames."""
    return str(image_name).split("_")[0]


def make_splits(
    metadata_path: str | Path,
    output_path: str | Path,
    finding: str = "Cardiomegaly",
    seed: int = 485,
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
) -> pd.DataFrame:
    """Filter a finding and assign each patient to exactly one split."""
    if not 0 < train_fraction < 1 or not 0 < val_fraction < 1:
        raise ValueError("train_fraction and val_fraction must be between 0 and 1")
    if train_fraction + val_fraction >= 1:
        raise ValueError("train_fraction + val_fraction must be less than 1")

    metadata = pd.read_csv(metadata_path)
    required = {"Image Index", "Finding Labels", "Patient ID"}
    missing = required - set(metadata.columns)
    if missing:
        raise ValueError(f"Metadata is missing columns: {sorted(missing)}")

    rows = metadata[["Image Index", "Finding Labels", "Patient ID"]].copy()
    rows["label"] = rows["Finding Labels"].map(
        lambda labels: int(finding in str(labels).split("|"))
    )
    rows["patient_id"] = rows["Patient ID"].astype(str)
    rows = rows.drop_duplicates(subset=["Image Index"])

    patients = rows[["patient_id", "label"]].drop_duplicates("patient_id")
    train_patients, remainder = train_test_split(
        patients,
        test_size=1 - train_fraction,
        random_state=seed,
        stratify=patients["label"] if patients["label"].nunique() > 1 else None,
    )
    val_share_of_remainder = val_fraction / (1 - train_fraction)
    val_patients, test_patients = train_test_split(
        remainder,
        test_size=1 - val_share_of_remainder,
        random_state=seed,
        stratify=remainder["label"] if remainder["label"].nunique() > 1 else None,
    )

    split_by_patient = {
        **dict.fromkeys(train_patients.patient_id, "train"),
        **dict.fromkeys(val_patients.patient_id, "val"),
        **dict.fromkeys(test_patients.patient_id, "test"),
    }
    rows["split"] = rows["patient_id"].map(split_by_patient)
    rows = rows[["Image Index", "patient_id", "label", "split"]]

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(output, index=False)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--finding", default="Cardiomegaly")
    parser.add_argument("--seed", type=int, default=485)
    args = parser.parse_args()
    result = make_splits(args.metadata, args.output, args.finding, args.seed)
    print(result.groupby(["split", "label"]).size().to_string())


if __name__ == "__main__":
    main()
