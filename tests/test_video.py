"""Synthetic unit tests for anpr.video and tools.fetch_reader (no weights required)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from anpr.plates import ALPHABET, INDEX, PAD, SLOTS, decode
from anpr.video import (
    DETECTOR_OUTPUT_SHAPE,
    READER_HEIGHT,
    READER_OUTPUT_NAME,
    READER_WIDTH,
    Detection,
    IoUTracker,
    OnnxPlateReader,
    Track,
    decide_track,
    format_summary,
    letterbox,
    parse_yolo_output,
    preprocess_reader_crop,
    probs_to_log_probs,
    process_video,
    raw_greedy,
    unletterbox_box,
)

FORBIDDEN_FINE_KEYS = {"fine", "fines", "challan", "amount", "penalty", "violation"}


def _make_probs(text: str, main_prob: float = 0.96, overrides: dict[int, tuple[str, float]] | None = None) -> np.ndarray:
    """Create a synthetic softmax (SLOTS, len(ALPHABET)) probability matrix."""
    padded = text.ljust(SLOTS, PAD)
    assert len(padded) == SLOTS
    probs = np.zeros((SLOTS, len(ALPHABET)), dtype=np.float64)
    for slot, ch in enumerate(padded):
        if overrides and slot in overrides:
            alt_ch, alt_p = overrides[slot]
            rest = (1.0 - main_prob - alt_p) / (len(ALPHABET) - 2)
            probs[slot, :] = rest
            probs[slot, INDEX[ch]] = main_prob
            probs[slot, INDEX[alt_ch]] = alt_p
        else:
            rest = (1.0 - main_prob) / (len(ALPHABET) - 1)
            probs[slot, :] = rest
            probs[slot, INDEX[ch]] = main_prob
    return probs


def _make_log_probs(text: str, main_prob: float = 0.96, overrides: dict[int, tuple[str, float]] | None = None) -> np.ndarray:
    return np.log(np.clip(_make_probs(text, main_prob=main_prob, overrides=overrides), 1e-12, 1.0))


def _load_fetch_reader():
    path = Path(__file__).resolve().parent.parent / "tools" / "fetch_reader.py"
    spec = importlib.util.spec_from_file_location("fetch_reader", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- Geometry & Detector ---


@pytest.mark.parametrize("shape", [(720, 1280, 3), (1080, 600, 3), (640, 640, 3)])
def test_letterbox_and_unletterbox_round_trip(shape):
    h, w, _ = shape
    frame = np.zeros(shape, dtype=np.uint8)
    tensor, tf = letterbox(frame, 640)

    assert tensor.shape == (1, 3, 640, 640)
    assert tensor.dtype == np.float32
    assert 0.0 <= tensor.min() <= tensor.max() <= 1.0

    orig_box = (w * 0.2, h * 0.3, w * 0.6, h * 0.5)
    sx = tf.new_w / tf.orig_w
    sy = tf.new_h / tf.orig_h
    lb_box = (
        orig_box[0] * sx + tf.pad_left,
        orig_box[1] * sy + tf.pad_top,
        orig_box[2] * sx + tf.pad_left,
        orig_box[3] * sy + tf.pad_top,
    )
    recovered = unletterbox_box(lb_box, tf)
    assert recovered is not None
    assert np.allclose(recovered, orig_box, atol=1e-4)


def test_unletterbox_bounds_and_rejects_degenerate():
    _, tf = letterbox(np.zeros((480, 640, 3), dtype=np.uint8), 640)
    clamped = unletterbox_box((-50, -50, 700, 700), tf)
    assert clamped == (0.0, 0.0, 640.0, 480.0)
    assert unletterbox_box((10, 10, 10, 20), tf) is None
    assert unletterbox_box((-20, 10, -5, 40), tf) is None


def test_parse_yolo_output_filters_nms_and_validates_shape():
    _, tf = letterbox(np.zeros((480, 640, 3), dtype=np.uint8), 640)
    raw = np.zeros(DETECTOR_OUTPUT_SHAPE, dtype=np.float32)

    # Box A (high score) and Box B (duplicate overlapping Box A, lower score)
    raw[0, :, 0] = [320.0, 320.0, 100.0, 40.0, 0.90]
    raw[0, :, 1] = [322.0, 321.0, 98.0, 38.0, 0.70]
    # Box C (separate, valid)
    raw[0, :, 2] = [120.0, 200.0, 80.0, 30.0, 0.60]
    # Box D (below conf threshold)
    raw[0, :, 3] = [500.0, 400.0, 60.0, 25.0, 0.10]

    dets = parse_yolo_output(raw, tf, conf_threshold=0.25, nms_iou_threshold=0.45)
    assert len(dets) == 2
    assert dets[0].score == pytest.approx(0.90)
    assert dets[1].score == pytest.approx(0.60)
    for d in dets:
        x1, y1, x2, y2 = d.box
        assert 0.0 <= x1 < x2 <= 640.0
        assert 0.0 <= y1 < y2 <= 480.0

    with pytest.raises(ValueError, match="expected detector output"):
        parse_yolo_output(np.zeros((1, 84, 8400), dtype=np.float32), tf)


@pytest.mark.parametrize("bad_conf", [0.0, -0.1, 1.1])
def test_parse_yolo_output_rejects_invalid_conf(bad_conf):
    _, tf = letterbox(np.zeros((480, 640, 3), dtype=np.uint8), 640)
    raw = np.zeros(DETECTOR_OUTPUT_SHAPE, dtype=np.float32)
    with pytest.raises(ValueError, match="conf_threshold"):
        parse_yolo_output(raw, tf, conf_threshold=bad_conf)


@pytest.mark.parametrize("bad_iou", [0.0, -0.1, 1.1])
def test_parse_yolo_output_rejects_invalid_nms_iou(bad_iou):
    _, tf = letterbox(np.zeros((480, 640, 3), dtype=np.uint8), 640)
    raw = np.zeros(DETECTOR_OUTPUT_SHAPE, dtype=np.float32)
    with pytest.raises(ValueError, match="nms_iou_threshold"):
        parse_yolo_output(raw, tf, nms_iou_threshold=bad_iou)


# --- Reader Preprocessing & Probabilities ---


def test_preprocess_reader_crop_rgb_uint8_nhwc():
    # Pure BGR red (0, 0, 255) should become RGB (255, 0, 0)
    crop = np.zeros((20, 50, 3), dtype=np.uint8)
    crop[:, :, 2] = 255
    batch = preprocess_reader_crop(crop)

    assert batch.shape == (1, READER_HEIGHT, READER_WIDTH, 3)
    assert batch.dtype == np.uint8
    assert batch[0, 0, 0].tolist() == [255, 0, 0]


def test_probs_to_log_probs_validation():
    probs = _make_probs("MH12AB1234")
    lp = probs_to_log_probs(probs[None, ...])
    assert lp.shape == (1, SLOTS, len(ALPHABET))
    assert raw_greedy(lp[0]) == "MH12AB1234"

    with pytest.raises(ValueError, match="shape"):
        probs_to_log_probs(probs)  # missing batch dim

    bad_sum = probs[None, ...] * 2.0
    with pytest.raises(ValueError, match="softmax"):
        probs_to_log_probs(bad_sum)

    neg = probs[None, ...].copy()
    neg[0, 0, 0] = -0.1
    with pytest.raises(ValueError, match="negative"):
        probs_to_log_probs(neg)


# --- Tracking ---


def test_tracker_associates_and_expires():
    tracker = IoUTracker(iou_threshold=0.3, max_missed=1, ambiguity_margin=0.1)

    m0 = tracker.update(0, [Detection((10, 10, 110, 50), 0.9)])
    assert len(m0) == 1
    tid1 = m0[0][0].track_id

    m1 = tracker.update(2, [Detection((14, 10, 114, 50), 0.85)])
    assert m1[0][0].track_id == tid1

    # Two missed updates expire track 1 (max_missed=1)
    tracker.update(4, [])
    tracker.update(6, [])
    assert len(tracker.active) == 0
    assert len(tracker.finished) == 1

    m4 = tracker.update(8, [Detection((10, 10, 110, 50), 0.9)])
    assert m4[0][0].track_id != tid1

    all_tracks = tracker.finalize()
    assert [t.track_id for t in all_tracks] == [tid1, m4[0][0].track_id]
    assert all_tracks[0].frames == [0, 2]
    assert all_tracks[1].frames == [8]


def test_tracker_rejects_ambiguous_competing_detections():
    tracker = IoUTracker(iou_threshold=0.3, max_missed=5, ambiguity_margin=0.1)
    m0 = tracker.update(0, [Detection((100, 100, 200, 140), 0.9)])
    t1 = m0[0][0]

    # Two symmetric detections equidistant from t1 -> both above threshold, margin == 0
    d_left = Detection((90, 100, 190, 140), 0.8)
    d_right = Detection((110, 100, 210, 140), 0.8)
    m1 = tracker.update(1, [d_left, d_right])

    assert m1 == []
    assert t1.frames == [0]
    assert len(tracker.active) == 1  # no duplicate tracks spawned


def test_tracker_rejects_ambiguous_crossing_tracks():
    tracker = IoUTracker(iou_threshold=0.3, max_missed=5, ambiguity_margin=0.1)
    m0 = tracker.update(
        0,
        [Detection((90, 100, 190, 140), 0.9), Detection((110, 100, 210, 140), 0.9)],
    )
    assert len(m0) == 2

    # One detection right in the middle -> equally overlaps both tracks
    m1 = tracker.update(1, [Detection((100, 100, 200, 140), 0.85)])
    assert m1 == []
    assert len(tracker.active) == 2
    assert all(t.frames == [0] for t in tracker.active)


# --- Decision / Uncertainty ---


def _build_track(reads: list[tuple[int, np.ndarray]], track_id: int = 1) -> Track:
    track = Track(
        track_id=track_id,
        last_frame=reads[0][0],
        last_step=1,
        last_box=(0.0, 0.0, 100.0, 40.0),
    )
    for step, (frame_idx, lp) in enumerate(reads, start=1):
        track.add_observation(frame_idx, step, (0.0, 0.0, 100.0, 40.0), 0.9)
        track.add_reading(frame_idx, lp, quality=0.9)
    return track


def test_decide_track_review_on_two_matching_valid_raw_frames():
    track = _build_track(
        [
            (0, _make_log_probs("MH12AB1234")),
            (2, _make_log_probs("MH12AB1234")),
        ]
    )
    rec = decide_track(track)
    assert rec["status"] == "review"
    assert rec["plate"] == "MH12AB1234"
    assert rec["agreement"] == pytest.approx(1.0)
    assert rec["matching_frames"] == 2
    assert rec["reason"] is None
    assert not (FORBIDDEN_FINE_KEYS & set(rec.keys()))


def test_decide_track_declines_single_frame_or_duplicate_same_frame():
    single = _build_track([(0, _make_log_probs("MH12AB1234"))])
    rec_single = decide_track(single)
    assert rec_single["status"] == "unreadable"
    assert rec_single["plate"] is None
    assert rec_single["reason"] == "insufficient_matching_frames"

    with pytest.raises(ValueError, match="duplicate frame"):
        _build_track(
            [
                (0, _make_log_probs("MH12AB1234")),
                (0, _make_log_probs("MH12AB1234")),
            ]
        )

    dup_raw = _build_track([(0, _make_log_probs("MH12AB1234"))])
    dup_raw.raw_reads.append((0, "MH12AB1234"))
    rec_dup = decide_track(dup_raw)
    assert rec_dup["status"] == "unreadable"
    assert rec_dup["plate"] is None
    assert rec_dup["reason"] == "insufficient_matching_frames"


def test_decide_track_never_invents_plate_from_grammar():
    # Raw greedy reads "MH12AB123O" (letter O instead of digit 0) -> INVALID.
    # Format-aware decode() still happily "fixes" it to "MH12AB1230"!
    lp = _make_log_probs("MH12AB123O", main_prob=0.55, overrides={9: ("0", 0.40)})
    assert raw_greedy(lp) == "MH12AB123O"
    assert decode(lp, 1)[0].text == "MH12AB1230"

    track = _build_track([(0, lp), (2, lp)])
    rec = decide_track(track)
    assert rec["status"] == "unreadable"
    assert rec["plate"] is None
    assert rec["reason"] == "no_valid_raw_read"


def test_decide_track_declines_conflicting_valid_reads():
    track = _build_track(
        [
            (0, _make_log_probs("MH12AB1234")),
            (2, _make_log_probs("MH12AB1234")),
            (4, _make_log_probs("MH12AB1235")),
        ]
    )
    rec = decide_track(track)
    assert rec["status"] == "unreadable"
    assert rec["plate"] is None
    assert rec["reason"] == "conflicting_valid_reads"


def test_summary_excludes_plate_text(tmp_path):
    rec_ok = decide_track(
        _build_track(
            [(0, _make_log_probs("AP39TV1234")), (2, _make_log_probs("AP39TV1234"))],
            track_id=1,
        )
    )
    rec_bad = decide_track(_build_track([(0, _make_log_probs("INVALID"))], track_id=2))
    summary = format_summary([rec_ok, rec_bad], 4, 8, 2, tmp_path / "review.jsonl")
    assert "total=2" in summary
    assert "review=1" in summary
    assert "unreadable=1" in summary
    assert "AP39TV1234" not in summary
    assert "INVALID" not in summary


# --- Synthetic End-to-End Pipeline ---


def test_process_video_synthetic_jsonl(tmp_path):
    video_path = tmp_path / "synth.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (320, 240),
    )
    assert writer.isOpened()
    for _ in range(6):
        writer.write(np.full((240, 320, 3), 120, dtype=np.uint8))
    writer.release()

    out_path = tmp_path / "runs" / "review.jsonl"
    lp_valid = _make_log_probs("KA01AB1234")

    def fake_detector(_frame):
        return [Detection((40.0, 80.0, 200.0, 140.0), 0.92)]

    def fake_reader(_crop):
        return lp_valid

    records, processed, seen = process_video(
        video_path=video_path,
        detector=fake_detector,
        reader=fake_reader,
        output_path=out_path,
        stride=2,
        max_frames=3,
    )
    assert seen == 5
    assert processed == 3
    assert len(records) == 1

    lines = out_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["track_id"] == 1
    assert row["frames"] == [0, 2, 4]
    assert len(row["boxes"]) == 3
    assert row["status"] == "review"
    assert row["plate"] == "KA01AB1234"
    assert not (FORBIDDEN_FINE_KEYS & set(row.keys()))


def test_process_video_refuses_existing_output_and_input_video(tmp_path):
    video_path = tmp_path / "synth.avi"
    video_bytes = b"not-even-opened"
    video_path.write_bytes(video_bytes)

    def should_not_run(_x):
        raise AssertionError("pipeline should fail before reading frames")

    with pytest.raises(ValueError, match="input video"):
        process_video(
            video_path=video_path,
            detector=should_not_run,
            reader=should_not_run,
            output_path=video_path,
        )
    assert video_path.read_bytes() == video_bytes

    existing_out = tmp_path / "existing.jsonl"
    existing_out.write_text("keep-me\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="already exists"):
        process_video(
            video_path=video_path,
            detector=should_not_run,
            reader=should_not_run,
            output_path=existing_out,
        )
    assert existing_out.read_text(encoding="utf-8") == "keep-me\n"


# --- Checksum Download Helper ---


def test_fetch_reader_verifies_without_overwriting(tmp_path):
    mod = _load_fetch_reader()
    target = tmp_path / "reader.onnx"
    original = b"dummy-onnx-content"
    target.write_bytes(original)
    digest = mod.sha256_file(target)

    status = mod.fetch_reader(dest=target, url="http://invalid.local/unused", expected_sha256=digest)
    assert status == "verified"
    assert target.read_bytes() == original

    with pytest.raises(ValueError, match="Refusing to overwrite"):
        mod.fetch_reader(dest=target, url="http://invalid.local/unused", expected_sha256="0" * 64)
    assert target.read_bytes() == original


def test_onnx_plate_reader_missing_file_and_mocked_session(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="reader model not found"):
        OnnxPlateReader(tmp_path / "does_not_exist.onnx")

    class _FakeMeta:
        def __init__(self, name, shape, typ):
            self.name = name
            self.shape = shape
            self.type = typ

    class _FakeSession:
        def __init__(self, _path, providers):
            assert providers == ["CPUExecutionProvider"]

        def get_inputs(self):
            return [_FakeMeta("input", [None, READER_HEIGHT, READER_WIDTH, 3], "tensor(uint8)")]

        def get_outputs(self):
            return [_FakeMeta(READER_OUTPUT_NAME, [None, SLOTS, len(ALPHABET)], "tensor(float)")]

        def run(self, names, feeds):
            assert names == [READER_OUTPUT_NAME]
            assert feeds["input"].shape == (1, READER_HEIGHT, READER_WIDTH, 3)
            assert feeds["input"].dtype == np.uint8
            return [_make_probs("MH12AB1234")[None, ...].astype(np.float32)]

    import onnxruntime as ort

    dummy_model = tmp_path / "mock.onnx"
    dummy_model.write_bytes(b"mock")
    monkeypatch.setattr(ort, "InferenceSession", _FakeSession)

    reader = OnnxPlateReader(dummy_model)
    lp = reader(np.zeros((24, 80, 3), dtype=np.uint8))
    assert lp.shape == (SLOTS, len(ALPHABET))
    assert raw_greedy(lp) == "MH12AB1234"
