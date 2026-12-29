"""Offline local video ANPR pipeline for human review.

CLI:
    python -m anpr.video VIDEO --detector models/plate.onnx \\
        --reader models/cct_xs_v2_global.onnx --output runs/review.jsonl \\
        [--stride 2] [--max-frames N]

Design rules:
- CPU ONNX Runtime only.
- Detector expects YOLO11n single plate class output [1, 5, 8400] at 640x640
  RGB NCHW float32 / 255 with letterbox padding and NMS.
- Reader expects FastPlateOCR CCT XS v2 RGB uint8 NHWC linear stretch 128x64
  with verified named output ``plate`` of shape [batch, 10, 37] softmax probs
  matching ``anpr.plates.ALPHABET``.
- One-to-one IoU track association with expiry; ambiguous matches are rejected.
- Never invent plates from grammar: a track is marked ``review`` only when the
  exact raw greedy read is format-valid on >= 2 distinct frames with zero
  conflicting valid raw reads across the track and agrees with ``PlateVote``.
- One JSONL row per track, no fine/penalty fields, no plate text in console.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .fuse import PlateVote
from .plates import ALPHABET, PAD, SLOTS, is_valid

DETECTOR_INPUT_SIZE = 640
DETECTOR_OUTPUT_SHAPE = (1, 5, 8400)
READER_WIDTH = 128
READER_HEIGHT = 64
READER_OUTPUT_NAME = "plate"
LETTERBOX_COLOR = 114
PROB_EPS = 1e-12


@dataclass(frozen=True)
class LetterboxTransform:
    orig_w: int
    orig_h: int
    input_size: int
    scale: float
    new_w: int
    new_h: int
    pad_left: int
    pad_top: int


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in frame pixels
    score: float


@dataclass
class Track:
    track_id: int
    last_frame: int
    last_step: int
    last_box: tuple[float, float, float, float]
    frames: list[int] = field(default_factory=list)
    boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    vote: PlateVote = field(default_factory=PlateVote)
    raw_reads: list[tuple[int, str]] = field(default_factory=list)

    def add_observation(
        self,
        frame_idx: int,
        step: int,
        box: tuple[float, float, float, float],
        score: float,
    ) -> None:
        self.last_frame = frame_idx
        self.last_step = step
        self.last_box = box
        self.frames.append(int(frame_idx))
        self.boxes.append(box)
        self.scores.append(float(score))

    def add_reading(
        self,
        frame_idx: int,
        log_probs: np.ndarray,
        quality: float = 1.0,
    ) -> None:
        self.vote.add(frame_idx, log_probs, quality=quality)
        self.raw_reads.append((int(frame_idx), raw_greedy(log_probs)))


def raw_greedy(log_probs: np.ndarray) -> str:
    """Most likely character per slot, stripping only trailing padding."""
    lp = np.asarray(log_probs, dtype=float)
    if lp.shape != (SLOTS, len(ALPHABET)):
        raise ValueError(f"expected {(SLOTS, len(ALPHABET))}, got {lp.shape}")
    return "".join(ALPHABET[i] for i in lp.argmax(axis=1)).rstrip(PAD)


def letterbox(
    frame_bgr: np.ndarray,
    input_size: int = DETECTOR_INPUT_SIZE,
    color: int = LETTERBOX_COLOR,
) -> tuple[np.ndarray, LetterboxTransform]:
    """Letterbox a BGR image to square RGB NCHW float32 [0, 1] tensor."""
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError(f"expected HxWx3 BGR frame, got shape {frame_bgr.shape}")
    orig_h, orig_w = frame_bgr.shape[:2]
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError("frame dimensions must be positive")

    scale = min(input_size / orig_w, input_size / orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))
    pad_left = (input_size - new_w) // 2
    pad_top = (input_size - new_h) // 2

    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((input_size, input_size, 3), color, dtype=np.uint8)
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
    transform = LetterboxTransform(
        orig_w=orig_w,
        orig_h=orig_h,
        input_size=input_size,
        scale=scale,
        new_w=new_w,
        new_h=new_h,
        pad_left=pad_left,
        pad_top=pad_top,
    )
    return tensor[None, ...], transform


def unletterbox_box(
    box: Sequence[float],
    transform: LetterboxTransform,
) -> tuple[float, float, float, float] | None:
    """Map an xyxy box from letterboxed pixels back to bounded frame coords."""
    x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    sx = transform.new_w / transform.orig_w
    sy = transform.new_h / transform.orig_h

    ox1 = (x1 - transform.pad_left) / sx
    oy1 = (y1 - transform.pad_top) / sy
    ox2 = (x2 - transform.pad_left) / sx
    oy2 = (y2 - transform.pad_top) / sy

    ox1 = float(np.clip(ox1, 0.0, float(transform.orig_w)))
    oy1 = float(np.clip(oy1, 0.0, float(transform.orig_h)))
    ox2 = float(np.clip(ox2, 0.0, float(transform.orig_w)))
    oy2 = float(np.clip(oy2, 0.0, float(transform.orig_h)))

    if not np.isfinite([ox1, oy1, ox2, oy2]).all():
        return None
    if ox2 <= ox1 or oy2 <= oy1:
        return None
    return (ox1, oy1, ox2, oy2)


def compute_iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def iou_matrix(
    boxes_a: Sequence[tuple[float, float, float, float]],
    boxes_b: Sequence[tuple[float, float, float, float]],
) -> np.ndarray:
    mat = np.zeros((len(boxes_a), len(boxes_b)), dtype=float)
    for i, a in enumerate(boxes_a):
        for j, b in enumerate(boxes_b):
            mat[i, j] = compute_iou(a, b)
    return mat


def nms(detections: Sequence[Detection], iou_threshold: float = 0.45) -> list[Detection]:
    """Greedy class-agnostic non-maximum suppression."""
    if not (0.0 < iou_threshold <= 1.0):
        raise ValueError("nms_iou_threshold must be in (0, 1]")
    ordered = sorted(detections, key=lambda d: d.score, reverse=True)
    kept: list[Detection] = []
    for cand in ordered:
        if all(compute_iou(cand.box, prev.box) < iou_threshold for prev in kept):
            kept.append(cand)
    return kept


def parse_yolo_output(
    raw_output: np.ndarray,
    transform: LetterboxTransform,
    conf_threshold: float = 0.25,
    nms_iou_threshold: float = 0.45,
) -> list[Detection]:
    """Decode YOLO11n single-class [1, 5, 8400] output to bounded frame boxes."""
    if not (0.0 < conf_threshold <= 1.0):
        raise ValueError("conf_threshold must be in (0, 1]")
    if not (0.0 < nms_iou_threshold <= 1.0):
        raise ValueError("nms_iou_threshold must be in (0, 1]")
    arr = np.asarray(raw_output, dtype=np.float32)
    if arr.shape != DETECTOR_OUTPUT_SHAPE:
        raise ValueError(f"expected detector output {DETECTOR_OUTPUT_SHAPE}, got {arr.shape}")

    preds = arr[0].T  # (8400, 5): cx, cy, w, h, conf
    confs = preds[:, 4]
    keep_idx = np.nonzero(np.isfinite(confs) & (confs >= conf_threshold))[0]

    candidates: list[Detection] = []
    for idx in keep_idx:
        cx, cy, w, h, conf = preds[idx]
        if w <= 0.0 or h <= 0.0:
            continue
        box = unletterbox_box((cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5), transform)
        if box is not None:
            candidates.append(Detection(box=box, score=float(conf)))

    return nms(candidates, iou_threshold=nms_iou_threshold)


def crop_plate(
    frame_bgr: np.ndarray,
    box: tuple[float, float, float, float],
    pad_frac: float = 0.0,
) -> np.ndarray | None:
    """Slice a bounded plate crop from a BGR frame."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = box
    if pad_frac > 0.0:
        dx = (x2 - x1) * pad_frac
        dy = (y2 - y1) * pad_frac
        x1 -= dx
        y1 -= dy
        x2 += dx
        y2 += dy
    ix1 = int(np.clip(np.floor(x1), 0, w))
    iy1 = int(np.clip(np.floor(y1), 0, h))
    ix2 = int(np.clip(np.ceil(x2), 0, w))
    iy2 = int(np.clip(np.ceil(y2), 0, h))
    if ix2 <= ix1 or iy2 <= iy1:
        return None
    return frame_bgr[iy1:iy2, ix1:ix2]


def preprocess_reader_crop(crop_bgr: np.ndarray) -> np.ndarray:
    """Linear stretch a BGR crop to RGB uint8 NHWC (1, 64, 128, 3)."""
    if crop_bgr.ndim != 3 or crop_bgr.shape[2] != 3 or crop_bgr.size == 0:
        raise ValueError(f"expected non-empty HxWx3 BGR crop, got shape {crop_bgr.shape}")
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    stretched = cv2.resize(rgb, (READER_WIDTH, READER_HEIGHT), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(stretched, dtype=np.uint8)[None, ...]


def crop_quality(crop_bgr: np.ndarray, det_score: float = 1.0) -> float:
    """Heuristic crop quality in [0.05, 1.0] combining size, sharpness and conf."""
    h, w = crop_bgr.shape[:2]
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    size_term = min(1.0, (w * h) / (READER_WIDTH * READER_HEIGHT))
    sharp_term = min(1.0, sharpness / 250.0)
    conf_term = float(np.clip(det_score, 0.0, 1.0))
    return float(np.clip(0.35 * size_term + 0.35 * sharp_term + 0.30 * conf_term, 0.05, 1.0))


def probs_to_log_probs(probs: np.ndarray) -> np.ndarray:
    """Validate softmax [batch, 10, 37] output and convert to log probabilities."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (SLOTS, len(ALPHABET)):
        raise ValueError(
            f"expected reader '{READER_OUTPUT_NAME}' output shape "
            f"(batch, {SLOTS}, {len(ALPHABET)}), got {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError("reader output contains non-finite values")
    if (arr < -1e-6).any():
        raise ValueError("reader output contains negative probabilities")
    row_sums = arr.sum(axis=-1)
    if not np.allclose(row_sums, 1.0, atol=1e-2):
        raise ValueError(
            f"reader '{READER_OUTPUT_NAME}' output does not appear to be softmax "
            f"(row sum range [{row_sums.min():.4f}, {row_sums.max():.4f}])"
        )
    return np.log(np.clip(arr, PROB_EPS, 1.0))


class IoUTracker:
    """One-to-one IoU tracker with expiry and ambiguous-assignment rejection."""

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_missed: int = 5,
        ambiguity_margin: float = 0.1,
    ) -> None:
        if not (0.0 < iou_threshold <= 1.0):
            raise ValueError("iou_threshold must be in (0, 1]")
        if max_missed < 0:
            raise ValueError("max_missed must be >= 0")
        if ambiguity_margin < 0.0:
            raise ValueError("ambiguity_margin must be >= 0")
        self.iou_threshold = float(iou_threshold)
        self.max_missed = int(max_missed)
        self.ambiguity_margin = float(ambiguity_margin)
        self._next_id = 1
        self._step = 0
        self.active: list[Track] = []
        self.finished: list[Track] = []

    def update(self, frame_idx: int, detections: Sequence[Detection]) -> list[tuple[Track, Detection]]:
        """Associate detections to active tracks and return accepted (track, det) pairs."""
        self._step += 1
        step = self._step
        matched_pairs: list[tuple[Track, Detection]] = []
        matched_det_indices: set[int] = set()
        ambiguous_det_indices: set[int] = set()

        if self.active and detections:
            mat = iou_matrix([t.last_box for t in self.active], [d.box for d in detections])
            row_ind, col_ind = linear_sum_assignment(-mat)

            for ti, di in zip(row_ind, col_ind):
                score = float(mat[ti, di])
                if score < self.iou_threshold:
                    continue

                competing_dets = [
                    dj
                    for dj in range(len(detections))
                    if dj != di
                    and mat[ti, dj] >= self.iou_threshold
                    and (score - mat[ti, dj]) < self.ambiguity_margin
                ]
                competing_tracks = [
                    tj
                    for tj in range(len(self.active))
                    if tj != ti
                    and mat[tj, di] >= self.iou_threshold
                    and (score - mat[tj, di]) < self.ambiguity_margin
                ]

                if competing_dets or competing_tracks:
                    ambiguous_det_indices.add(int(di))
                    ambiguous_det_indices.update(int(dj) for dj in competing_dets)
                    continue

                track = self.active[ti]
                det = detections[di]
                track.add_observation(frame_idx, step, det.box, det.score)
                matched_pairs.append((track, det))
                matched_det_indices.add(int(di))

        # Spawn new tracks only for detections that are neither matched nor contested.
        for di, det in enumerate(detections):
            if di in matched_det_indices or di in ambiguous_det_indices:
                continue
            track = Track(
                track_id=self._next_id,
                last_frame=frame_idx,
                last_step=step,
                last_box=det.box,
            )
            self._next_id += 1
            track.add_observation(frame_idx, step, det.box, det.score)
            self.active.append(track)
            matched_pairs.append((track, det))

        # Expire tracks that have not been matched for more than max_missed steps.
        still_active: list[Track] = []
        for track in self.active:
            if (step - track.last_step) > self.max_missed:
                self.finished.append(track)
            else:
                still_active.append(track)
        self.active = still_active

        return matched_pairs

    def finalize(self) -> list[Track]:
        """Flush active tracks and return all tracks ordered by track_id."""
        self.finished.extend(self.active)
        self.active = []
        return sorted(self.finished, key=lambda t: t.track_id)


def decide_track(track: Track, min_matching_frames: int = 2) -> dict:
    """Build one review JSONL record without ever inventing a plate from grammar."""
    if min_matching_frames < 2:
        raise ValueError("min_matching_frames must be >= 2")

    valid_frames_by_text: dict[str, set[int]] = {}
    for frame_idx, raw_text in track.raw_reads:
        if raw_text and is_valid(raw_text):
            valid_frames_by_text.setdefault(raw_text, set()).add(int(frame_idx))

    status = "unreadable"
    plate: str | None = None
    agreement = 0.0
    matching_frames = 0
    reason: str | None = None

    if len(valid_frames_by_text) == 0:
        reason = "no_valid_raw_read"
    elif len(valid_frames_by_text) > 1:
        reason = "conflicting_valid_reads"
    else:
        raw_plate, frame_set = next(iter(valid_frames_by_text.items()))
        matching_frames = len(frame_set)
        if matching_frames < min_matching_frames:
            reason = "insufficient_matching_frames"
        else:
            candidates = track.vote.result(k=1)
            if not candidates or candidates[0].text != raw_plate:
                reason = "fused_disagreement"
            else:
                status = "review"
                plate = raw_plate
                agreement = round(float(track.vote.agreement(raw_plate)), 4)

    return {
        "track_id": int(track.track_id),
        "frames": [int(f) for f in track.frames],
        "boxes": [[round(float(v), 2) for v in box] for box in track.boxes],
        "status": status,
        "plate": plate,
        "agreement": agreement,
        "matching_frames": matching_frames,
        "reason": reason,
    }


def format_summary(
    records: Sequence[dict],
    frames_processed: int,
    frames_seen: int,
    stride: int,
    output_path: Path,
) -> str:
    """Format a console count summary without exposing any plate text."""
    review_count = sum(1 for r in records if r["status"] == "review")
    unreadable_count = sum(1 for r in records if r["status"] == "unreadable")
    return (
        f"Processed {frames_processed} frames (seen={frames_seen}, stride={stride}). "
        f"Tracks: total={len(records)}, review={review_count}, unreadable={unreadable_count}. "
        f"Output: {output_path}"
    )


class OnnxPlateDetector:
    """CPU ONNX Runtime wrapper for single-class YOLO11n [1, 5, 8400]."""

    def __init__(
        self,
        model_path: str | Path,
        conf_threshold: float = 0.25,
        nms_iou_threshold: float = 0.45,
    ) -> None:
        import onnxruntime as ort

        if not (0.0 < conf_threshold <= 1.0):
            raise ValueError("conf_threshold must be in (0, 1]")
        if not (0.0 < nms_iou_threshold <= 1.0):
            raise ValueError("nms_iou_threshold must be in (0, 1]")
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"detector model not found: {path}")

        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        if len(inputs) != 1:
            raise ValueError(f"expected 1 detector input, got {len(inputs)}")
        self.input_name = inputs[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.conf_threshold = conf_threshold
        self.nms_iou_threshold = nms_iou_threshold

    def __call__(self, frame_bgr: np.ndarray) -> list[Detection]:
        tensor, transform = letterbox(frame_bgr, DETECTOR_INPUT_SIZE)
        raw = self.session.run([self.output_name], {self.input_name: tensor})[0]
        return parse_yolo_output(
            raw,
            transform,
            conf_threshold=self.conf_threshold,
            nms_iou_threshold=self.nms_iou_threshold,
        )


class OnnxPlateReader:
    """CPU ONNX Runtime wrapper for FastPlateOCR CCT XS v2."""

    def __init__(self, model_path: str | Path) -> None:
        import onnxruntime as ort

        if not (0.0 < conf_threshold <= 1.0):
            raise ValueError("conf_threshold must be in (0, 1]")
        if not (0.0 < nms_iou_threshold <= 1.0):
            raise ValueError("nms_iou_threshold must be in (0, 1]")
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"reader model not found: {path}")

        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        if len(inputs) != 1:
            raise ValueError(f"expected 1 reader input, got {len(inputs)}")
        inp = inputs[0]
        if inp.type != "tensor(uint8)":
            raise ValueError(f"expected uint8 reader input, got {inp.type}")
        if len(inp.shape) != 4 or list(inp.shape[1:]) != [READER_HEIGHT, READER_WIDTH, 3]:
            raise ValueError(
                f"expected reader input shape [batch, {READER_HEIGHT}, {READER_WIDTH}, 3], "
                f"got {inp.shape}"
            )

        outputs = {o.name: o for o in self.session.get_outputs()}
        if READER_OUTPUT_NAME not in outputs:
            raise ValueError(
                f"reader model missing required output '{READER_OUTPUT_NAME}'; "
                f"found {sorted(outputs)}"
            )
        plate_out = outputs[READER_OUTPUT_NAME]
        if len(plate_out.shape) != 3 or list(plate_out.shape[1:]) != [SLOTS, len(ALPHABET)]:
            raise ValueError(
                f"expected reader '{READER_OUTPUT_NAME}' shape [batch, {SLOTS}, {len(ALPHABET)}], "
                f"got {plate_out.shape}"
            )

        self.input_name = inp.name

    def __call__(self, crop_bgr: np.ndarray) -> np.ndarray:
        batch = preprocess_reader_crop(crop_bgr)
        probs = self.session.run([READER_OUTPUT_NAME], {self.input_name: batch})[0]
        return probs_to_log_probs(probs)[0]


def process_video(
    video_path: str | Path,
    detector: Callable[[np.ndarray], list[Detection]],
    reader: Callable[[np.ndarray], np.ndarray],
    output_path: str | Path,
    stride: int = 2,
    max_frames: int | None = None,
    iou_threshold: float = 0.3,
    max_missed: int = 5,
    ambiguity_margin: float = 0.1,
    min_matching_frames: int = 2,
    pad_frac: float = 0.0,
) -> tuple[list[dict], int, int]:
    """Run offline detection, IoU tracking, reading and JSONL export."""
    if stride < 1:
        raise ValueError("stride must be >= 1")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be >= 1")

    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"video file not found: {video_path}")

    output_path = Path(output_path)
    if output_path.resolve() == video_path.resolve():
        raise ValueError(f"output path must not be the input video: {output_path}")
    if output_path.exists():
        raise FileExistsError(f"output path already exists: {output_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {video_path}")

    tracker = IoUTracker(
        iou_threshold=iou_threshold,
        max_missed=max_missed,
        ambiguity_margin=ambiguity_margin,
    )
    frames_seen = 0
    frames_processed = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx = frames_seen
            frames_seen += 1
            if frame_idx % stride != 0:
                continue

            detections = detector(frame)
            matched = tracker.update(frame_idx, detections)
            for track, det in matched:
                crop = crop_plate(frame, det.box, pad_frac=pad_frac)
                if crop is None:
                    continue
                log_probs = reader(crop)
                quality = crop_quality(crop, det.score)
                track.add_reading(frame_idx, log_probs, quality=quality)

            frames_processed += 1
            if max_frames is not None and frames_processed >= max_frames:
                break
    finally:
        cap.release()

    tracks = tracker.finalize()
    records = [decide_track(t, min_matching_frames=min_matching_frames) for t in tracks]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=True) + "\n")

    return records, frames_processed, frames_seen


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline CPU ONNX Runtime video ANPR review pipeline."
    )
    parser.add_argument("video", type=Path, help="Input video file path.")
    parser.add_argument("--detector", type=Path, required=True, help="YOLO11n plate ONNX path.")
    parser.add_argument("--reader", type=Path, required=True, help="FastPlateOCR ONNX path.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL file path.")
    parser.add_argument("--stride", type=int, default=2, help="Process every Nth frame (default: 2).")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on number of processed frames.",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Detector confidence threshold.")
    parser.add_argument("--nms-iou", type=float, default=0.45, help="Detector NMS IoU threshold.")
    parser.add_argument("--track-iou", type=float, default=0.3, help="Tracker IoU threshold.")
    parser.add_argument(
        "--max-missed",
        type=int,
        default=5,
        help="Processed steps before expiring an unmatched track.",
    )
    parser.add_argument(
        "--ambiguity-margin",
        type=float,
        default=0.1,
        help="Reject match when a competing pair is within this IoU margin.",
    )
    parser.add_argument(
        "--min-reads",
        type=int,
        default=2,
        help="Minimum distinct frames with identical valid raw greedy reads.",
    )
    parser.add_argument(
        "--pad",
        type=float,
        default=0.0,
        help="Optional fractional crop padding around detected plate boxes.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        detector = OnnxPlateDetector(
            args.detector,
            conf_threshold=args.conf,
            nms_iou_threshold=args.nms_iou,
        )
        reader = OnnxPlateReader(args.reader)
        records, frames_processed, frames_seen = process_video(
            video_path=args.video,
            detector=detector,
            reader=reader,
            output_path=args.output,
            stride=args.stride,
            max_frames=args.max_frames,
            iou_threshold=args.track_iou,
            max_missed=args.max_missed,
            ambiguity_margin=args.ambiguity_margin,
            min_matching_frames=args.min_reads,
            pad_frac=args.pad,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(format_summary(records, frames_processed, frames_seen, args.stride, args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
