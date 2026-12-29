"""Self-contained Kaggle training script for Amaravati Plate Pilot (YOLO11n).

Trains a pretrained YOLO11n detector on ``vid-1`` and ``vid-2`` and validates
strictly on ``vid-3`` (no random split). Exports the best checkpoint to static
FP32 ONNX ``[1, 5, 8400]`` (xywh + score, opset 17) and writes only:

- ``/kaggle/working/plate.onnx``
- ``/kaggle/working/best.pt``
- ``/kaggle/working/metrics.csv``
- ``/kaggle/working/summary.json``

All intermediate datasets, weights, caches, and training runs live in a
temporary directory outside ``/kaggle/working`` so no images are exported.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

ULTRALYTICS_VERSION = "8.3.236"
MODEL_WEIGHTS = "yolo11n.pt"
TRAIN_GROUPS = ("vid-1", "vid-2")
VAL_GROUPS = ("vid-3",)
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})
LABEL_EXTENSION = ".txt"
CLASSES_FILENAME = "classes.txt"

IMGSZ = 640
EPOCHS = 12
SEED = 42
DEVICE = 0
WORKERS = 2
OPSET = 17
EXPECTED_ONNX_INPUT_SHAPE = (1, 3, IMGSZ, IMGSZ)
EXPECTED_ONNX_OUTPUT_SHAPE = (1, 5, 8400)

KAGGLE_INPUT_ROOT = Path("/kaggle/input")
KAGGLE_WORKING_ROOT = Path("/kaggle/working")

_BBOX_TOL = 1e-3
_LOGGER_ENV = {
    "WANDB_DISABLED": "true",
    "WANDB_MODE": "disabled",
    "COMET_MODE": "DISABLED",
    "CLEARML_OFFLINE_MODE": "1",
    "NEPTUNE_MODE": "offline",
    "YOLO_VERBOSE": "false",
}
_DISABLED_ULTRALYTICS_SETTINGS = (
    "wandb",
    "mlflow",
    "comet",
    "clearml",
    "tensorboard",
    "neptune",
    "dvc",
    "hub",
    "raytune",
    "sync",
)


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_dataset_root(
    input_root: Path = KAGGLE_INPUT_ROOT,
    *,
    required_groups: tuple[str, ...] = TRAIN_GROUPS + VAL_GROUPS,
) -> Path:
    """Locate the dataset root under ``input_root`` dynamically via ``vid-1``."""
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input root does not exist: {input_root}")

    candidates: set[Path] = set()
    for dirpath, dirnames, _ in os.walk(input_root):
        if "vid-1" in dirnames:
            parent = Path(dirpath)
            if all((parent / group).is_dir() for group in required_groups):
                candidates.add(parent.resolve())

    if not candidates:
        raise FileNotFoundError(
            f"Could not find a dataset root containing {list(required_groups)} under {input_root}"
        )
    if len(candidates) > 1:
        listed = ", ".join(str(p) for p in sorted(candidates))
        raise RuntimeError(f"Found multiple matching dataset roots under {input_root}: {listed}")
    return next(iter(candidates))


def read_class_names(dataset_root: Path) -> list[str]:
    """Read and validate ``classes.txt`` for single-class plate detection."""
    classes_path = dataset_root / CLASSES_FILENAME
    if not classes_path.is_file():
        raise FileNotFoundError(f"Missing {CLASSES_FILENAME} at {classes_path}")

    names = [line.strip() for line in classes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(names) != 1:
        raise ValueError(f"Expected exactly 1 class in {classes_path}, found {len(names)}: {names}")
    return names


def validate_label_file(label_path: Path, *, num_classes: int = 1) -> int:
    """Validate a YOLO detection label file and return its bounding-box count."""
    text = label_path.read_text(encoding="utf-8")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line_no, line in enumerate(lines, start=1):
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{label_path}:{line_no}: expected 5 fields, got {len(parts)}")
        try:
            class_id = int(parts[0])
        except ValueError as exc:
            raise ValueError(f"{label_path}:{line_no}: invalid class id {parts[0]!r}") from exc
        if not 0 <= class_id < num_classes:
            raise ValueError(f"{label_path}:{line_no}: class id {class_id} out of range [0, {num_classes - 1}]")
        try:
            x, y, w, h = (float(v) for v in parts[1:])
        except ValueError as exc:
            raise ValueError(f"{label_path}:{line_no}: non-numeric box coordinates: {line!r}") from exc
        if not all(math.isfinite(v) for v in (x, y, w, h)):
            raise ValueError(f"{label_path}:{line_no}: non-finite box coordinates: {line!r}")
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            raise ValueError(f"{label_path}:{line_no}: normalized box out of range: {(x, y, w, h)}")
        if x - w / 2.0 < -_BBOX_TOL or x + w / 2.0 > 1.0 + _BBOX_TOL:
            raise ValueError(f"{label_path}:{line_no}: box extends outside horizontal bounds: {(x, y, w, h)}")
        if y - h / 2.0 < -_BBOX_TOL or y + h / 2.0 > 1.0 + _BBOX_TOL:
            raise ValueError(f"{label_path}:{line_no}: box extends outside vertical bounds: {(x, y, w, h)}")
    return len(lines)


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def _collect_group_pairs(group_dir: Path) -> list[tuple[Path, Path]]:
    images_by_stem: dict[str, Path] = {}
    labels_by_stem: dict[str, Path] = {}

    for entry in sorted(group_dir.iterdir()):
        if not entry.is_file():
            continue
        suffix = entry.suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            if entry.stem in images_by_stem:
                raise ValueError(f"Duplicate image stem in {group_dir}: {entry.stem}")
            images_by_stem[entry.stem] = entry
        elif suffix == LABEL_EXTENSION:
            labels_by_stem[entry.stem] = entry

    if not images_by_stem:
        raise ValueError(f"No images found in group directory: {group_dir}")

    missing_labels = sorted(set(images_by_stem) - set(labels_by_stem))
    if missing_labels:
        raise ValueError(f"Missing label files in {group_dir}: {missing_labels}")

    orphan_labels = sorted(set(labels_by_stem) - set(images_by_stem))
    if orphan_labels:
        raise ValueError(f"Orphan label files without images in {group_dir}: {orphan_labels}")

    return [(images_by_stem[stem], labels_by_stem[stem]) for stem in sorted(images_by_stem)]


def prepare_dataset(
    dataset_root: Path,
    output_dir: Path,
    *,
    train_groups: tuple[str, ...] = TRAIN_GROUPS,
    val_groups: tuple[str, ...] = VAL_GROUPS,
) -> dict[str, Any]:
    """Validate groups/labels/duplicates and materialize a YOLO dataset layout.

    Uses ``vid-1`` + ``vid-2`` for training and ``vid-3`` for validation with
    no random split. Prefixes output filenames with ``<group>__`` so identical
    frame names across videos never collide.
    """
    overlap = sorted(set(train_groups) & set(val_groups))
    if overlap:
        raise ValueError(f"Groups assigned to both train and val: {overlap}")

    class_names = read_class_names(dataset_root)
    num_classes = len(class_names)

    split_plan: list[tuple[str, str]] = [(g, "train") for g in train_groups] + [(g, "val") for g in val_groups]
    records: list[tuple[str, str, Path, Path, int]] = []
    hashes: dict[str, list[tuple[str, str, Path]]] = {}
    group_counts: dict[str, dict[str, int]] = {}
    split_counts: dict[str, dict[str, int]] = {
        "train": {"images": 0, "boxes": 0, "empty_labels": 0},
        "val": {"images": 0, "boxes": 0, "empty_labels": 0},
    }

    for group, split in split_plan:
        group_dir = dataset_root / group
        if not group_dir.is_dir():
            raise FileNotFoundError(f"Missing required group directory: {group_dir}")

        pairs = _collect_group_pairs(group_dir)
        g_boxes = 0
        g_empty = 0

        for image_path, label_path in pairs:
            if image_path.stat().st_size == 0:
                raise ValueError(f"Empty image file: {image_path}")
            box_count = validate_label_file(label_path, num_classes=num_classes)
            digest = sha256_file(image_path)
            hashes.setdefault(digest, []).append((split, group, image_path))
            records.append((group, split, image_path, label_path, box_count))
            g_boxes += box_count
            if box_count == 0:
                g_empty += 1

        group_counts[group] = {"images": len(pairs), "boxes": g_boxes, "empty_labels": g_empty}
        split_counts[split]["images"] += len(pairs)
        split_counts[split]["boxes"] += g_boxes
        split_counts[split]["empty_labels"] += g_empty

    cross_group_dups: dict[str, list[str]] = {}
    within_group_dup_count = 0
    for digest, entries in hashes.items():
        if len(entries) > 1:
            unique_groups = {group for _, group, _ in entries}
            if len(unique_groups) > 1:
                cross_group_dups[digest] = [f"{group}/{path.name}" for _, group, path in entries]
            else:
                within_group_dup_count += len(entries) - 1

    if cross_group_dups:
        details = "; ".join(f"{digest[:12]}: {items}" for digest, items in sorted(cross_group_dups.items()))
        raise ValueError(f"Exact duplicate images found across groups: {details}")

    output_dir = output_dir.resolve()
    for split in ("train", "val"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    for group, split, image_path, label_path, _ in records:
        safe_stem = f"{group}__{image_path.stem}"
        _link_or_copy(image_path, output_dir / "images" / split / f"{safe_stem}{image_path.suffix.lower()}")
        _link_or_copy(label_path, output_dir / "labels" / split / f"{safe_stem}{LABEL_EXTENSION}")

    data_yaml_path = output_dir / "data.yaml"
    data_cfg = {
        "path": str(output_dir),
        "train": "images/train",
        "val": "images/val",
        "nc": num_classes,
        "names": {idx: name for idx, name in enumerate(class_names)},
    }
    data_yaml_path.write_text(yaml.safe_dump(data_cfg, sort_keys=False), encoding="utf-8")

    return {
        "data_yaml": str(data_yaml_path),
        "class_names": class_names,
        "train_groups": list(train_groups),
        "val_groups": list(val_groups),
        "group_counts": group_counts,
        "split_counts": split_counts,
        "total_images": sum(s["images"] for s in split_counts.values()),
        "total_boxes": sum(s["boxes"] for s in split_counts.values()),
        "cross_group_duplicates": 0,
        "within_group_duplicates": within_group_dup_count,
    }


def parse_best_metrics(metrics_csv: Path) -> dict[str, Any]:
    """Extract best validation metrics from Ultralytics ``results.csv``."""
    with metrics_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [{k.strip(): v.strip() for k, v in row.items() if k is not None} for row in reader]

    if not rows:
        raise ValueError(f"No metric rows found in {metrics_csv}")

    def _to_float(row: dict[str, str], key: str) -> float | None:
        raw = row.get(key)
        if raw is None or raw == "":
            return None
        try:
            value = float(raw)
        except ValueError:
            return None
        return value if math.isfinite(value) else None

    def _score(row: dict[str, str]) -> tuple[float, float]:
        map50_95 = _to_float(row, "metrics/mAP50-95(B)")
        map50 = _to_float(row, "metrics/mAP50(B)")
        return (
            map50_95 if map50_95 is not None else float("-inf"),
            map50 if map50 is not None else float("-inf"),
        )

    best_row = max(rows, key=_score)
    parsed_best: dict[str, float | int | str] = {}
    for key, raw in best_row.items():
        val = _to_float(best_row, key)
        parsed_best[key] = val if val is not None else raw

    best_epoch_raw = _to_float(best_row, "epoch")
    final_epoch_raw = _to_float(rows[-1], "epoch")
    return {
        "best_epoch": int(best_epoch_raw) if best_epoch_raw is not None else None,
        "final_epoch": int(final_epoch_raw) if final_epoch_raw is not None else None,
        "epochs_recorded": len(rows),
        "best_metrics": parsed_best,
    }


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _ensure_dependencies() -> None:
    current = _package_version("ultralytics")
    if current != ULTRALYTICS_VERSION:
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-input",
                "--quiet",
                f"ultralytics=={ULTRALYTICS_VERSION}",
            ]
        )

    if _package_version("onnx") is None:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--no-input", "--quiet", "onnx>=1.14.0"]
        )


def _disable_external_logging(config_dir: Path) -> None:
    os.environ.update(_LOGGER_ENV)
    os.environ["YOLO_CONFIG_DIR"] = str(config_dir)
    os.environ["MLFLOW_TRACKING_URI"] = f"file://{(config_dir / 'mlruns').as_posix()}"


def _configure_ultralytics_settings() -> None:
    from ultralytics import settings

    updates = {key: False for key in _DISABLED_ULTRALYTICS_SETTINGS if key in settings}
    if updates:
        settings.update(updates)


def verify_onnx_model(
    onnx_path: Path,
    *,
    expected_input_shape: tuple[int, ...] = EXPECTED_ONNX_INPUT_SHAPE,
    expected_output_shape: tuple[int, ...] = EXPECTED_ONNX_OUTPUT_SHAPE,
    expected_opset: int = OPSET,
) -> dict[str, Any]:
    """Validate exported ONNX opset, static shapes, and optional ORT forward pass."""
    import onnx

    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)

    opset_versions = {op.domain or "ai.onnx": op.version for op in model.opset_import}
    default_opset = opset_versions.get("ai.onnx")
    if default_opset != expected_opset:
        raise ValueError(f"Expected ONNX opset {expected_opset}, got {default_opset} ({opset_versions})")

    def _dims(value_info: Any) -> tuple[int | str, ...]:
        shape = value_info.type.tensor_type.shape
        return tuple(d.dim_value if d.dim_value > 0 else d.dim_param for d in shape.dim)

    inputs = [{"name": inp.name, "shape": list(_dims(inp))} for inp in model.graph.input]
    outputs = [{"name": out.name, "shape": list(_dims(out))} for out in model.graph.output]

    if len(inputs) != 1 or tuple(inputs[0]["shape"]) != expected_input_shape:
        raise ValueError(f"Unexpected ONNX inputs: {inputs} (expected single {list(expected_input_shape)})")
    if len(outputs) != 1 or tuple(outputs[0]["shape"]) != expected_output_shape:
        raise ValueError(f"Unexpected ONNX outputs: {outputs} (expected single {list(expected_output_shape)})")

    ort_verified = False
    if _package_version("onnxruntime") is not None:
        import numpy as np
        import onnxruntime as ort

        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        dummy = np.zeros(expected_input_shape, dtype=np.float32)
        result = session.run(None, {inputs[0]["name"]: dummy})
        if len(result) != 1 or tuple(result[0].shape) != expected_output_shape:
            raise ValueError(f"ONNX Runtime output mismatch: {[r.shape for r in result]}")
        if not bool(np.isfinite(result[0]).all()):
            raise ValueError("ONNX Runtime returned non-finite values on zero input")
        ort_verified = True

    return {
        "opset": default_opset,
        "inputs": inputs,
        "outputs": outputs,
        "size_bytes": onnx_path.stat().st_size,
        "ort_verified": ort_verified,
    }


def _collect_versions() -> dict[str, str | None]:
    return {
        "python": platform.python_version(),
        "ultralytics": _package_version("ultralytics"),
        "torch": _package_version("torch"),
        "torchvision": _package_version("torchvision"),
        "onnx": _package_version("onnx"),
        "onnxruntime": _package_version("onnxruntime"),
        "numpy": _package_version("numpy"),
        "pyyaml": _package_version("PyYAML"),
    }


def main() -> None:
    if not KAGGLE_WORKING_ROOT.exists():
        KAGGLE_WORKING_ROOT.mkdir(parents=True, exist_ok=True)

    _ensure_dependencies()

    with tempfile.TemporaryDirectory(prefix="amaravati_plate_pilot_") as tmp_dir_str:
        tmp_root = Path(tmp_dir_str).resolve()
        _disable_external_logging(tmp_root / "config")
        _configure_ultralytics_settings()

        import torch
        from ultralytics import YOLO

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required (device=0), but torch.cuda.is_available() is False")

        dataset_root = find_dataset_root(KAGGLE_INPUT_ROOT)
        split_info = prepare_dataset(dataset_root, tmp_root / "dataset")

        orig_cwd = Path.cwd()
        os.chdir(tmp_root)
        try:
            model = YOLO(str(tmp_root / MODEL_WEIGHTS))
            results = model.train(
                data=split_info["data_yaml"],
                imgsz=IMGSZ,
                epochs=EPOCHS,
                seed=SEED,
                deterministic=True,
                device=DEVICE,
                fliplr=0.0,
                flipud=0.0,
                plots=False,
                workers=WORKERS,
                cache=False,
                project=str(tmp_root / "runs"),
                name="pilot",
                exist_ok=True,
                save=True,
                verbose=True,
            )

            save_dir = Path(results.save_dir) if results is not None else tmp_root / "runs" / "pilot"
            best_pt_src = save_dir / "weights" / "best.pt"
            metrics_csv_src = save_dir / "results.csv"
            if not best_pt_src.is_file():
                raise FileNotFoundError(f"Expected best checkpoint not found: {best_pt_src}")
            if not metrics_csv_src.is_file():
                raise FileNotFoundError(f"Expected metrics CSV not found: {metrics_csv_src}")

            best_model = YOLO(str(best_pt_src))
            exported_path = Path(
                best_model.export(
                    format="onnx",
                    imgsz=IMGSZ,
                    opset=OPSET,
                    dynamic=False,
                    simplify=False,
                    half=False,
                    nms=False,
                )
            )
            if not exported_path.is_file():
                raise FileNotFoundError(f"Exported ONNX file not found: {exported_path}")

            onnx_info = verify_onnx_model(exported_path)
            metrics_summary = parse_best_metrics(metrics_csv_src)

            plate_onnx_dst = KAGGLE_WORKING_ROOT / "plate.onnx"
            best_pt_dst = KAGGLE_WORKING_ROOT / "best.pt"
            metrics_csv_dst = KAGGLE_WORKING_ROOT / "metrics.csv"
            summary_json_dst = KAGGLE_WORKING_ROOT / "summary.json"

            shutil.copy2(exported_path, plate_onnx_dst)
            shutil.copy2(best_pt_src, best_pt_dst)
            shutil.copy2(metrics_csv_src, metrics_csv_dst)

            summary = {
                "kernel_id": "akashsaladi/amaravati-plate-pilot",
                "dataset_root": str(dataset_root),
                "model": MODEL_WEIGHTS,
                "hyperparameters": {
                    "imgsz": IMGSZ,
                    "epochs": EPOCHS,
                    "seed": SEED,
                    "deterministic": True,
                    "device": DEVICE,
                    "fliplr": 0.0,
                    "flipud": 0.0,
                    "plots": False,
                    "workers": WORKERS,
                    "cache": False,
                    "opset": OPSET,
                },
                "split": {
                    key: value
                    for key, value in split_info.items()
                    if key != "data_yaml"
                },
                "validation": metrics_summary,
                "onnx": onnx_info,
                "versions": _collect_versions(),
                "gpu": torch.cuda.get_device_name(DEVICE),
                "artifacts": {
                    "plate_onnx": plate_onnx_dst.name,
                    "best_pt": best_pt_dst.name,
                    "metrics_csv": metrics_csv_dst.name,
                    "summary_json": summary_json_dst.name,
                },
            }
            summary_json_dst.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        finally:
            os.chdir(orig_cwd)


if __name__ == "__main__":
    main()
