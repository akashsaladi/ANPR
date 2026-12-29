"""Synthetic unit tests for anpr.evaluate (no weights or real dataset required)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from anpr.evaluate import (
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_IOU_THRESHOLD,
    evaluate_archive,
    main,
    match_detections,
    parse_yolo_labels,
)
from anpr.video import Detection


def _encode_jpg(width: int = 100, height: int = 80) -> bytes:
    img = np.full((height, width, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _write_zip(path: Path, entries: dict[str, bytes | str]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return path


def test_parse_yolo_labels_converts_and_validates():
    boxes = parse_yolo_labels("0 0.5 0.5 0.4 0.2\n\n", width=100, height=50)
    assert boxes == [(pytest.approx(30.0), pytest.approx(20.0), pytest.approx(70.0), pytest.approx(30.0))]
    assert parse_yolo_labels("   \n", width=100, height=50) == []

    for bad in ("1 0.5 0.5 0.2 0.2", "0 0.5 0.5 0.2", "0 0.5 0.5 0.0 0.2", "0 1.5 0.5 0.2 0.2", "0 a b c d"):
        with pytest.raises(ValueError):
            parse_yolo_labels(bad, width=100, height=50)


def test_match_detections_descending_score_one_to_one():
    gt = [(10.0, 10.0, 50.0, 50.0)]
    dets = [
        Detection((12.0, 10.0, 52.0, 50.0), 0.6),  # matches gt, lower score
        Detection((10.0, 10.0, 50.0, 50.0), 0.9),  # matches gt, higher score
        Detection((80.0, 80.0, 90.0, 90.0), 0.8),  # false positive
    ]
    assert match_detections(dets, gt, iou_threshold=0.5) == (1, 2, 0)
    assert match_detections([], gt, iou_threshold=0.5) == (0, 0, 1)


def test_evaluate_archive_reads_only_vid3_and_computes_aggregates(tmp_path):
    jpg = _encode_jpg(100, 100)
    archive = _write_zip(
        tmp_path / "data.zip",
        {
            "vid-1/a.jpg": b"not-a-jpg-must-not-be-read",
            "vid-1/a.txt": "corrupt",
            "vid-2/b.jpg": b"not-a-jpg-must-not-be-read",
            "vid-3/sub/c.jpg": b"not-a-jpg-must-not-be-read",
            "other/vid-3/d.jpg": b"not-a-jpg-must-not-be-read",
            "vid-3/001.jpg": jpg,
            "vid-3/001.txt": "0 0.5 0.5 0.4 0.4\n",  # (30,30,70,70)
            "vid-3/002.jpg": jpg,
            "vid-3/002.txt": "",  # negative image
        },
    )

    calls = 0

    def fake_detector(_frame):
        nonlocal calls
        calls += 1
        if calls == 1:
            return [
                Detection((30.0, 30.0, 70.0, 70.0), 0.9),  # TP
                Detection((30.0, 30.0, 70.0, 70.0), 0.7),  # dup -> FP
            ]
        return [Detection((0.0, 0.0, 10.0, 10.0), 0.5)]  # FP on negative image

    report = evaluate_archive(archive, fake_detector)
    assert report == {
        "split": "vid-3",
        "conf_threshold": DEFAULT_CONF_THRESHOLD,
        "iou_threshold": DEFAULT_IOU_THRESHOLD,
        "images": 2,
        "ground_truth": 1,
        "predictions": 3,
        "tp": 1,
        "fp": 2,
        "fn": 0,
        "precision": pytest.approx(1.0 / 3.0),
        "recall": pytest.approx(1.0),
    }


def test_evaluate_archive_handles_missing_empty_and_corrupt_inputs(tmp_path):
    noop = lambda _frame: []

    with pytest.raises(FileNotFoundError):
        evaluate_archive(tmp_path / "missing.zip", noop)

    bad_zip = tmp_path / "bad.zip"
    bad_zip.write_bytes(b"not a zip")
    with pytest.raises(zipfile.BadZipFile):
        evaluate_archive(bad_zip, noop)

    empty_zip = _write_zip(tmp_path / "empty.zip", {"vid-1/a.jpg": _encode_jpg()})
    with pytest.raises(ValueError, match="no vid-3"):
        evaluate_archive(empty_zip, noop)

    missing_lbl = _write_zip(tmp_path / "nolbl.zip", {"vid-3/001.jpg": _encode_jpg()})
    with pytest.raises(ValueError, match="missing paired label"):
        evaluate_archive(missing_lbl, noop)

    corrupt_img = _write_zip(tmp_path / "corrupt_img.zip", {"vid-3/001.jpg": b"garbage", "vid-3/001.txt": ""})
    with pytest.raises(ValueError, match="corrupt image"):
        evaluate_archive(corrupt_img, noop)

    bad_utf8 = _write_zip(tmp_path / "bad_utf8.zip", {"vid-3/001.jpg": _encode_jpg(), "vid-3/001.txt": b"\xff\xfe"})
    with pytest.raises(ValueError, match="non-UTF-8"):
        evaluate_archive(bad_utf8, noop)


def test_cli_outputs_json_aggregates_only(tmp_path, monkeypatch, capsys):
    archive = _write_zip(
        tmp_path / "data.zip",
        {"vid-3/001.jpg": _encode_jpg(100, 100), "vid-3/001.txt": "0 0.5 0.5 0.2 0.2\n"},
    )
    model = tmp_path / "plate.onnx"
    model.write_bytes(b"dummy")
    seen_conf: list[float] = []

    class DummyDetector:
        def __init__(self, model_path, conf_threshold=0.25):
            assert Path(model_path) == model
            seen_conf.append(conf_threshold)

        def __call__(self, _frame):
            return [Detection((40.0, 40.0, 60.0, 60.0), 0.9)]

    monkeypatch.setattr("anpr.evaluate.OnnxPlateDetector", DummyDetector)
    rc = main(["--archive", str(archive), "--detector", str(model)])
    assert rc == 0
    assert seen_conf == [0.25]

    out = capsys.readouterr().out.strip()
    data = json.loads(out)
    assert data["tp"] == 1 and data["fp"] == 0 and data["fn"] == 0
    assert data["precision"] == 1.0 and data["recall"] == 1.0
    for forbidden in ("plate", "text", "ocr", "map"):
        assert forbidden not in out.lower()
