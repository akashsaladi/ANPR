"""Offline validation CLI for YOLO11n plate detector on zip ``vid-3`` split.

CLI:
    python -m anpr.evaluate --archive data/indian-vehicle-number-plate-yolo-annotation.zip \\
        --detector models/plate.onnx
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath

import cv2
import numpy as np

from .video import Detection, OnnxPlateDetector, compute_iou

VAL_GROUP = "vid-3"
DEFAULT_CONF_THRESHOLD = 0.25
DEFAULT_IOU_THRESHOLD = 0.5
_BBOX_TOL = 1e-3

Box = tuple[float, float, float, float]


def parse_yolo_labels(text: str, width: int, height: int, source: str = "<label>") -> list[Box]:
    """Convert normalized YOLO class-0 lines (cls cx cy w h) to pixel xyxy boxes."""
    if width <= 0 or height <= 0:
        raise ValueError(f"{source}: image dimensions must be positive")
    boxes: list[Box] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{source}:{line_no}: expected 5 fields, got {len(parts)}")
        try:
            class_id = int(parts[0])
        except ValueError as exc:
            raise ValueError(f"{source}:{line_no}: invalid class id {parts[0]!r}") from exc
        if class_id != 0:
            raise ValueError(f"{source}:{line_no}: expected class 0, got {class_id}")
        try:
            cx, cy, w, h = (float(v) for v in parts[1:])
        except ValueError as exc:
            raise ValueError(f"{source}:{line_no}: non-numeric box coordinates") from exc
        if not all(math.isfinite(v) for v in (cx, cy, w, h)):
            raise ValueError(f"{source}:{line_no}: non-finite box coordinates")
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            raise ValueError(f"{source}:{line_no}: normalized box out of range")
        if cx - w * 0.5 < -_BBOX_TOL or cx + w * 0.5 > 1.0 + _BBOX_TOL:
            raise ValueError(f"{source}:{line_no}: box extends outside horizontal bounds")
        if cy - h * 0.5 < -_BBOX_TOL or cy + h * 0.5 > 1.0 + _BBOX_TOL:
            raise ValueError(f"{source}:{line_no}: box extends outside vertical bounds")
        x1 = max(0.0, (cx - w * 0.5) * width)
        y1 = max(0.0, (cy - h * 0.5) * height)
        x2 = min(float(width), (cx + w * 0.5) * width)
        y2 = min(float(height), (cy + h * 0.5) * height)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"{source}:{line_no}: degenerate box after pixel conversion")
        boxes.append((x1, y1, x2, y2))
    return boxes


def match_detections(
    detections: Sequence[Detection],
    targets: Sequence[Box],
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> tuple[int, int, int]:
    """One-to-one greedy matching in descending score order; returns (tp, fp, fn)."""
    if not (0.0 < iou_threshold <= 1.0):
        raise ValueError("iou_threshold must be in (0, 1]")
    ordered = sorted(detections, key=lambda d: d.score, reverse=True)
    matched_gt: set[int] = set()
    tp = 0
    fp = 0
    for det in ordered:
        best_idx: int | None = None
        best_iou = -1.0
        for idx, gt_box in enumerate(targets):
            if idx in matched_gt:
                continue
            iou = compute_iou(det.box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx is not None and best_iou >= iou_threshold:
            matched_gt.add(best_idx)
            tp += 1
        else:
            fp += 1
    fn = len(targets) - len(matched_gt)
    return tp, fp, fn


def _collect_val_pairs(zf: zipfile.ZipFile) -> list[tuple[zipfile.ZipInfo, zipfile.ZipInfo]]:
    images: dict[str, zipfile.ZipInfo] = {}
    labels: dict[str, zipfile.ZipInfo] = {}

    for info in zf.infolist():
        if info.is_dir():
            continue
        norm = info.filename.replace("\\", "/")
        parts = PurePosixPath(norm).parts
        if len(parts) != 2 or parts[0] != VAL_GROUP:
            continue
        p = PurePosixPath(parts[1])
        suffix = p.suffix.lower()
        if suffix == ".jpg":
            if p.stem in images:
                raise ValueError(f"duplicate image stem in {VAL_GROUP}/: {p.stem}")
            images[p.stem] = info
        elif suffix == ".txt":
            if p.stem in labels:
                raise ValueError(f"duplicate label stem in {VAL_GROUP}/: {p.stem}")
            labels[p.stem] = info

    if not images:
        raise ValueError(f"no {VAL_GROUP}/*.jpg entries found in archive")

    pairs: list[tuple[zipfile.ZipInfo, zipfile.ZipInfo]] = []
    for stem in sorted(images):
        label_info = labels.get(stem)
        if label_info is None:
            raise ValueError(f"missing paired label for {VAL_GROUP}/{PurePosixPath(images[stem].filename.replace(chr(92), '/')).name}")
        pairs.append((images[stem], label_info))
    return pairs


def evaluate_archive(
    archive_path: str | Path,
    detector: Callable[[np.ndarray], list[Detection]],
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> dict[str, int | float | str]:
    """Evaluate detector strictly on ``vid-3/*.jpg`` and paired ``.txt`` entries."""
    path = Path(archive_path)
    if not path.is_file():
        raise FileNotFoundError(f"archive not found: {path}")

    tp = fp = fn = 0
    images = 0
    ground_truth = 0
    predictions = 0

    with zipfile.ZipFile(path, "r") as zf:
        pairs = _collect_val_pairs(zf)
        for img_info, label_info in pairs:
            raw_img = zf.read(img_info)
            if not raw_img:
                raise ValueError(f"empty image entry: {img_info.filename}")
            frame = cv2.imdecode(np.frombuffer(raw_img, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None or frame.size == 0:
                raise ValueError(f"corrupt image entry: {img_info.filename}")

            try:
                label_text = zf.read(label_info).decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"non-UTF-8 label entry: {label_info.filename}") from exc

            height, width = frame.shape[:2]
            targets = parse_yolo_labels(label_text, width, height, source=label_info.filename)
            detections = detector(frame)

            cur_tp, cur_fp, cur_fn = match_detections(detections, targets, iou_threshold=iou_threshold)
            tp += cur_tp
            fp += cur_fp
            fn += cur_fn
            images += 1
            ground_truth += len(targets)
            predictions += len(detections)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "split": VAL_GROUP,
        "conf_threshold": float(conf_threshold),
        "iou_threshold": float(iou_threshold),
        "images": images,
        "ground_truth": ground_truth,
        "predictions": predictions,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline validation of ONNX plate detector on zip vid-3 split."
    )
    parser.add_argument("--archive", type=Path, required=True, help="Dataset zip archive path.")
    parser.add_argument("--detector", type=Path, required=True, help="YOLO11n plate ONNX path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        detector = OnnxPlateDetector(args.detector, conf_threshold=DEFAULT_CONF_THRESHOLD)
        report = evaluate_archive(
            args.archive,
            detector=detector,
            conf_threshold=DEFAULT_CONF_THRESHOLD,
            iou_threshold=DEFAULT_IOU_THRESHOLD,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
