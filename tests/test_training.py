"""Offline unit tests for Kaggle dataset preparation and metadata helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
KAGGLE_DIR = REPO_ROOT / "training" / "kaggle"
sys.path.insert(0, str(KAGGLE_DIR))

import train  # noqa: E402


def _write_sample(group_dir: Path, stem: str, image_bytes: bytes, label_text: str) -> None:
    group_dir.mkdir(parents=True, exist_ok=True)
    (group_dir / f"{stem}.jpg").write_bytes(image_bytes)
    (group_dir / f"{stem}.txt").write_text(label_text, encoding="utf-8")


def _make_fake_dataset(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "classes.txt").write_text("number_plate\n", encoding="utf-8")
    _write_sample(
        root / "vid-1",
        "frame-1",
        b"fake-jpg-vid1-1",
        "0 0.5 0.5 0.2 0.1\n",
    )
    _write_sample(
        root / "vid-1",
        "frame-2",
        b"fake-jpg-vid1-2",
        "0 0.3 0.4 0.1 0.05\n0 0.7 0.6 0.12 0.06\n",
    )
    # Intentionally reuse stem "frame-1" across groups to verify collision-free naming.
    _write_sample(
        root / "vid-2",
        "frame-1",
        b"fake-jpg-vid2-1",
        "0 0.45 0.55 0.18 0.08\n",
    )
    _write_sample(
        root / "vid-3",
        "frame-1",
        b"fake-jpg-vid3-1",
        "0 0.6 0.7 0.15 0.07\n",
    )
    return root


def test_find_dataset_root_nested(tmp_path: Path) -> None:
    nested = tmp_path / "input" / "datasets" / "deepakat002" / "plates"
    _make_fake_dataset(nested)
    assert train.find_dataset_root(tmp_path / "input") == nested.resolve()


def test_prepare_dataset_grouped_split_and_yaml(tmp_path: Path) -> None:
    dataset_root = _make_fake_dataset(tmp_path / "raw")
    prepared_dir = tmp_path / "prepared"

    info = train.prepare_dataset(dataset_root, prepared_dir)

    assert info["class_names"] == ["number_plate"]
    assert info["train_groups"] == ["vid-1", "vid-2"]
    assert info["val_groups"] == ["vid-3"]
    assert info["group_counts"] == {
        "vid-1": {"images": 2, "boxes": 3, "empty_labels": 0},
        "vid-2": {"images": 1, "boxes": 1, "empty_labels": 0},
        "vid-3": {"images": 1, "boxes": 1, "empty_labels": 0},
    }
    assert info["split_counts"] == {
        "train": {"images": 3, "boxes": 4, "empty_labels": 0},
        "val": {"images": 1, "boxes": 1, "empty_labels": 0},
    }
    assert info["cross_group_duplicates"] == 0
    assert info["within_group_duplicates"] == 0

    train_images = sorted(p.name for p in (prepared_dir / "images" / "train").iterdir())
    val_images = sorted(p.name for p in (prepared_dir / "images" / "val").iterdir())
    assert train_images == ["vid-1__frame-1.jpg", "vid-1__frame-2.jpg", "vid-2__frame-1.jpg"]
    assert val_images == ["vid-3__frame-1.jpg"]

    train_labels = sorted(p.name for p in (prepared_dir / "labels" / "train").iterdir())
    val_labels = sorted(p.name for p in (prepared_dir / "labels" / "val").iterdir())
    assert train_labels == ["vid-1__frame-1.txt", "vid-1__frame-2.txt", "vid-2__frame-1.txt"]
    assert val_labels == ["vid-3__frame-1.txt"]

    data_cfg = yaml.safe_load((prepared_dir / "data.yaml").read_text(encoding="utf-8"))
    assert data_cfg["train"] == "images/train"
    assert data_cfg["val"] == "images/val"
    assert data_cfg["nc"] == 1
    assert data_cfg["names"] == {0: "number_plate"}


def test_prepare_dataset_rejects_cross_group_duplicate(tmp_path: Path) -> None:
    dataset_root = _make_fake_dataset(tmp_path / "raw")
    (dataset_root / "vid-3" / "frame-1.jpg").write_bytes(b"fake-jpg-vid1-1")

    with pytest.raises(ValueError, match="Exact duplicate images found across groups"):
        train.prepare_dataset(dataset_root, tmp_path / "prepared")


def test_prepare_dataset_rejects_invalid_label(tmp_path: Path) -> None:
    dataset_root = _make_fake_dataset(tmp_path / "raw")
    (dataset_root / "vid-2" / "frame-1.txt").write_text("1 0.5 0.5 0.2 0.1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="class id 1 out of range"):
        train.prepare_dataset(dataset_root, tmp_path / "prepared")


def test_prepare_dataset_rejects_missing_label_file(tmp_path: Path) -> None:
    dataset_root = _make_fake_dataset(tmp_path / "raw")
    (dataset_root / "vid-1" / "frame-2.txt").unlink()

    with pytest.raises(ValueError, match="Missing label files"):
        train.prepare_dataset(dataset_root, tmp_path / "prepared")


def test_parse_best_metrics_selects_highest_map50_95(tmp_path: Path) -> None:
    csv_path = tmp_path / "results.csv"
    csv_path.write_text(
        "epoch, metrics/precision(B), metrics/recall(B), metrics/mAP50(B), metrics/mAP50-95(B)\n"
        "1, 0.70, 0.65, 0.72, 0.40\n"
        "2, 0.85, 0.80, 0.88, 0.56\n"
        "3, 0.80, 0.78, 0.84, 0.52\n",
        encoding="utf-8",
    )
    summary = train.parse_best_metrics(csv_path)
    assert summary["best_epoch"] == 2
    assert summary["final_epoch"] == 3
    assert summary["epochs_recorded"] == 3
    assert summary["best_metrics"]["metrics/mAP50-95(B)"] == pytest.approx(0.56)


def test_kernel_metadata_contract() -> None:
    meta = json.loads((KAGGLE_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "akashsaladi/amaravati-plate-pilot"
    assert meta["title"] == "Amaravati Plate Pilot"
    assert meta["code_file"] == "train.py"
    assert meta["language"] == "python"
    assert meta["kernel_type"] == "script"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is True
    assert meta["dataset_sources"] == ["deepakat002/indian-vehicle-number-plate-yolo-annotation"]
