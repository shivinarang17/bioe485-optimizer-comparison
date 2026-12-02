from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.dataset import ChestXrayDataset
from src.model import SmallChestXrayCNN
from src.prepare import make_splits
from src.train import classification_metrics, make_optimizer, train_run


def test_make_splits_is_patient_disjoint_and_deterministic(tmp_path):
    rows = []
    for patient_number in range(20):
        patient_id = f"patient-{patient_number:02d}"
        label = "Cardiomegaly" if patient_number % 2 else "No Finding"
        for image_number in range(2):
            rows.append({
                "Image Index": f"{patient_number:04d}_{image_number:03d}.png",
                "Finding Labels": label,
                "Patient ID": patient_id,
            })
    metadata_path = tmp_path / "metadata.csv"
    output_a = tmp_path / "splits_a.csv"
    output_b = tmp_path / "splits_b.csv"
    pd.DataFrame(rows).to_csv(metadata_path, index=False)

    split_a = make_splits(metadata_path, output_a, seed=485)
    split_b = make_splits(metadata_path, output_b, seed=485)

    pd.testing.assert_frame_equal(split_a, split_b)
    assert set(split_a["split"]) == {"train", "val", "test"}
    patient_sets = {name: set(split_a.loc[split_a["split"] == name, "patient_id"]) for name in ["train", "val", "test"]}
    assert not patient_sets["train"] & patient_sets["val"]
    assert not patient_sets["train"] & patient_sets["test"]
    assert not patient_sets["val"] & patient_sets["test"]


def test_dataset_returns_normalized_grayscale_tensor(tmp_path):
    image_root = tmp_path / "images"
    image_root.mkdir()
    Image.fromarray(np.full((8, 10), 255, dtype=np.uint8)).save(image_root / "image.png")
    split_path = tmp_path / "splits.csv"
    pd.DataFrame([{"Image Index": "image.png", "patient_id": "p1", "label": 1, "split": "train"}]).to_csv(split_path, index=False)

    dataset = ChestXrayDataset(split_path, image_root, "train", image_size=16)
    image, label = dataset[0]
    assert image.shape == (1, 16, 16)
    assert image.dtype == torch.float32
    assert torch.allclose(image, torch.ones_like(image))
    assert label == 1


def test_optimizer_factory_and_model_output():
    model = SmallChestXrayCNN()
    assert isinstance(make_optimizer("sgd", model.parameters(), 0.01, 0.0), torch.optim.SGD)
    assert isinstance(make_optimizer("momentum", model.parameters(), 0.01, 0.0), torch.optim.SGD)
    assert make_optimizer("momentum", model.parameters(), 0.01, 0.0).defaults["momentum"] == 0.9
    assert isinstance(make_optimizer("adam", model.parameters(), 0.01, 0.0), torch.optim.Adam)
    assert model(torch.randn(3, 1, 32, 32)).shape == (3,)
    with pytest.raises(ValueError):
        make_optimizer("not-an-optimizer", model.parameters(), 0.01, 0.0)


def test_classification_metrics_handles_balanced_and_single_class_inputs():
    balanced = classification_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], threshold=0.5)
    assert balanced["auroc"] == 1.0
    assert balanced["auprc"] == 1.0
    assert balanced["sensitivity"] == 1.0
    assert balanced["specificity"] == 1.0

    single_class = classification_metrics([0, 0], [0.1, 0.2], threshold=0.5)
    assert np.isnan(single_class["auroc"])
    assert np.isnan(single_class["auprc"])


def test_train_run_saves_best_checkpoint_and_outputs(tmp_path):
    image_root = tmp_path / "images"
    image_root.mkdir()
    rows = []
    splits = ["train"] * 6 + ["val"] * 4 + ["test"] * 4
    labels = [0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1]
    for index, (split, label) in enumerate(zip(splits, labels)):
        name = f"{index:04d}.png"
        Image.fromarray(np.full((16, 16), 40 + label * 180, dtype=np.uint8)).save(image_root / name)
        rows.append({"Image Index": name, "patient_id": f"p{index}", "label": label, "split": split})
    split_path = tmp_path / "splits.csv"
    pd.DataFrame(rows).to_csv(split_path, index=False)
    run_dir = tmp_path / "run"
    config = {
        "seed": 485,
        "image_root": str(image_root),
        "split_csv": str(split_path),
        "image_size": 16,
        "batch_size": 2,
        "num_workers": 0,
        "epochs": 2,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "optimizer": "adam",
        "momentum": 0.9,
        "device": "cpu",
    }

    summary = train_run(config, run_dir)
    metrics = pd.read_csv(run_dir / "metrics.csv")
    assert len(metrics) == 2
    assert metrics["is_best"].sum() == 1
    assert summary["best_epoch"] == int(metrics.loc[metrics["is_best"], "epoch"].iloc[0])
    assert summary["selection_metric"] == "val_auprc"
    for filename in ["config.json", "metrics.csv", "summary.json", "model.pt", "training_curves.png"]:
        assert (run_dir / filename).exists()
