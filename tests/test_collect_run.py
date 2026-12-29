"""Mocked unit tests for tools/collect_run.py (zero network / Kaggle calls)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
sys.path.insert(0, str(TOOLS_DIR))

import collect_run  # noqa: E402


def _completed(args: list[str], returncode: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=args, returncode=returncode, stdout=stdout, stderr=stderr)


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('akashsaladi/amaravati-plate-pilot/1 has status "KernelWorkerStatus.QUEUED"', "QUEUED"),
        ('akashsaladi/amaravati-plate-pilot/1 has status "KernelWorkerStatus.RUNNING"', "RUNNING"),
        ('akashsaladi/amaravati-plate-pilot/1 has status "KernelWorkerStatus.COMPLETE"', "COMPLETE"),
        ('akashsaladi/amaravati-plate-pilot/1 has status "KernelWorkerStatus.ERROR"', "ERROR"),
        ('owner/slug has status "KernelWorkerStatus.CANCEL_REQUESTED"', "CANCEL_REQUESTED"),
        ('owner/slug has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"', "CANCEL_ACKNOWLEDGED"),
        ('status: "complete"', "COMPLETE"),
    ],
)
def test_parse_kernel_status(raw: str, expected: str) -> None:
    assert collect_run.parse_kernel_status(raw) == expected


@pytest.mark.parametrize("bad", ["", "no status here", 'has status "KernelWorkerStatus.MYSTERY"'])
def test_parse_kernel_status_rejects_unknown(bad: str) -> None:
    with pytest.raises(ValueError):
        collect_run.parse_kernel_status(bad)


def test_validate_kernel_ref() -> None:
    assert collect_run.validate_kernel_ref("akashsaladi/amaravati-plate-pilot/1") == "akashsaladi/amaravati-plate-pilot/1"
    assert collect_run.validate_kernel_ref("owner/slug") == "owner/slug"
    for bad in ("--force", "owner", "owner/slug/0", "owner/slug/1/extra"):
        with pytest.raises(ValueError):
            collect_run.validate_kernel_ref(bad)


def test_find_kaggle_cli_prefers_venv_sibling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scripts = tmp_path / "Scripts"
    scripts.mkdir()
    py = scripts / "python.exe"
    py.write_bytes(b"")
    kaggle = scripts / "kaggle.exe"
    kaggle.write_bytes(b"")
    monkeypatch.setattr(collect_run.shutil, "which", lambda _name: "C:/other/kaggle.exe")
    assert collect_run.find_kaggle_cli(py) == str(kaggle)


def test_find_kaggle_cli_falls_back_to_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    py = tmp_path / "python.exe"
    py.write_bytes(b"")
    monkeypatch.setattr(collect_run.shutil, "which", lambda _name: "C:/bin/kaggle.exe")
    assert collect_run.find_kaggle_cli(py) == "C:/bin/kaggle.exe"


def test_poll_queued_then_complete_logs_state_only() -> None:
    clock = _FakeClock()
    logs: list[str] = []
    responses = iter(
        [
            _completed([], stdout='owner/slug/1 has status "KernelWorkerStatus.QUEUED" SENSITIVE_TOKEN'),
            _completed([], stdout='owner/slug/1 has status "KernelWorkerStatus.COMPLETE" SENSITIVE_TOKEN'),
        ]
    )
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs):
        calls.append(cmd)
        return next(responses)

    state = collect_run.poll_until_complete(
        "owner/slug/1",
        "kaggle.exe",
        wait_minutes=5,
        poll_seconds=60,
        run_cmd=fake_run,
        clock=clock,
        sleep=clock.sleep,
        log=logs.append,
    )
    assert state == "COMPLETE"
    assert calls == [
        ["kaggle.exe", "kernels", "status", "owner/slug/1"],
        ["kaggle.exe", "kernels", "status", "owner/slug/1"],
    ]
    assert clock.sleeps == [60]
    assert all("SENSITIVE_TOKEN" not in line for line in logs)
    assert "state=QUEUED" in logs[0]
    assert "state=COMPLETE" in logs[1]


def test_poll_fails_on_error_and_never_downloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archive = tmp_path / "data.zip"
    archive.write_bytes(b"zip")
    dest = tmp_path / "pilot-v1"
    monkeypatch.setattr(collect_run, "find_kaggle_cli", lambda _py=None: "kaggle.exe")
    commands: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs):
        commands.append(cmd)
        return _completed(cmd, stdout='owner/slug/1 has status "KernelWorkerStatus.ERROR"')

    with pytest.raises(RuntimeError, match="state=ERROR"):
        collect_run.collect_run(
            kernel="owner/slug/1",
            archive=archive,
            dest=dest,
            wait_minutes=2,
            poll_seconds=60,
            run_cmd=fake_run,
        )

    assert len(commands) == 1
    assert commands[0][:3] == ["kaggle.exe", "kernels", "status"]
    assert not dest.exists()


def test_poll_fails_on_cancel_and_never_downloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archive = tmp_path / "data.zip"
    archive.write_bytes(b"zip")
    dest = tmp_path / "pilot-v1"
    monkeypatch.setattr(collect_run, "find_kaggle_cli", lambda _py=None: "kaggle.exe")
    commands: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs):
        commands.append(cmd)
        return _completed(cmd, stdout='owner/slug/1 has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"')

    with pytest.raises(RuntimeError, match="CANCEL_ACKNOWLEDGED"):
        collect_run.collect_run(
            kernel="owner/slug/1",
            archive=archive,
            dest=dest,
            wait_minutes=2,
            poll_seconds=60,
            run_cmd=fake_run,
        )

    assert len(commands) == 1
    assert not dest.exists()


def test_poll_times_out_safely_without_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archive = tmp_path / "data.zip"
    archive.write_bytes(b"zip")
    dest = tmp_path / "pilot-v1"
    clock = _FakeClock()
    monkeypatch.setattr(collect_run, "find_kaggle_cli", lambda _py=None: "kaggle.exe")
    commands: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs):
        commands.append(cmd)
        assert kwargs["timeout"] <= 60
        return _completed(cmd, stdout='owner/slug/1 has status "KernelWorkerStatus.QUEUED"')

    with pytest.raises(TimeoutError, match="last state=QUEUED"):
        collect_run.collect_run(
            kernel="owner/slug/1",
            archive=archive,
            dest=dest,
            wait_minutes=1.5,
            poll_seconds=60,
            run_cmd=fake_run,
            clock=clock,
            sleep=clock.sleep,
        )

    assert len(commands) == 2
    assert clock.sleeps == [60, 30]
    assert not dest.exists()


def test_poll_handles_subprocess_timeout() -> None:
    def fake_run(cmd: list[str], **kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout"])

    with pytest.raises(TimeoutError, match="timed out"):
        collect_run.poll_until_complete(
            "owner/slug/1",
            "kaggle.exe",
            wait_minutes=1,
            run_cmd=fake_run,
            clock=_FakeClock(),
        )


def test_collect_run_happy_path_no_force_and_no_plate_text_logged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "dataset.zip"
    archive.write_bytes(b"zip")
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"mp4")
    reader = tmp_path / "cct_xs_v2_global.onnx"
    reader.write_bytes(b"onnx")
    dest = tmp_path / "pilot-v1"
    logs: list[str] = []
    commands: list[list[str]] = []

    monkeypatch.setattr(collect_run, "find_kaggle_cli", lambda _py=None: "kaggle.exe")

    def fake_run(cmd: list[str], **kwargs):
        commands.append(cmd)
        assert "--force" not in cmd
        if cmd[:3] == ["kaggle.exe", "kernels", "status"]:
            return _completed(cmd, stdout='owner/slug/1 has status "KernelWorkerStatus.COMPLETE"')
        if cmd[:3] == ["kaggle.exe", "kernels", "output"]:
            out_dir = Path(cmd[cmd.index("-p") + 1])
            for name in collect_run.EXPECTED_FILES:
                (out_dir / name).write_bytes(b"artifact")
            return _completed(cmd)
        if "-m" in cmd and "anpr.evaluate" in cmd:
            return _completed(
                cmd,
                stdout=json.dumps(
                    {
                        "split": "vid-3",
                        "images": 50,
                        "ground_truth": 84,
                        "predictions": 60,
                        "tp": 50,
                        "fp": 10,
                        "fn": 34,
                        "precision": 50 / 60,
                        "recall": 50 / 84,
                    }
                ),
            )
        if "-m" in cmd and "anpr.video" in cmd:
            out_jsonl = Path(cmd[cmd.index("--output") + 1])
            out_jsonl.write_text(
                json.dumps({"track_id": 1, "status": "review", "plate": "AP09AB1234"}) + "\n"
                + json.dumps({"track_id": 2, "status": "unreadable", "plate": None}) + "\n",
                encoding="utf-8",
            )
            return _completed(cmd, stdout="Processed 10 frames. AP09AB1234")
        raise AssertionError(f"unexpected command: {cmd}")

    report = collect_run.collect_run(
        kernel="akashsaladi/amaravati-plate-pilot/1",
        archive=archive,
        dest=dest,
        video=video,
        reader=reader,
        wait_minutes=5,
        python_executable="python.exe",
        run_cmd=fake_run,
        log=logs.append,
    )

    assert len(commands) == 4
    assert commands[1] == [
        "kaggle.exe",
        "kernels",
        "output",
        "akashsaladi/amaravati-plate-pilot/1",
        "-p",
        str(dest),
    ]
    assert commands[2] == [
        "python.exe",
        "-m",
        "anpr.evaluate",
        "--archive",
        str(archive),
        "--detector",
        str(dest / "plate.onnx"),
    ]
    assert commands[3] == [
        "python.exe",
        "-m",
        "anpr.video",
        str(video),
        "--detector",
        str(dest / "plate.onnx"),
        "--reader",
        str(reader),
        "--output",
        str(dest / "review.jsonl"),
    ]

    saved = json.loads((dest / "evaluation.json").read_text(encoding="utf-8"))
    assert saved == report
    assert saved["evaluate"]["tp"] == 50
    assert saved["video"] == {
        "output": "review.jsonl",
        "tracks_total": 2,
        "tracks_review": 1,
        "tracks_unreadable": 1,
    }
    assert "AP09AB1234" not in json.dumps(saved)
    assert all("AP09AB1234" not in line for line in logs)


def test_download_outputs_asserts_four_expected_files(tmp_path: Path) -> None:
    dest = tmp_path / "pilot-missing"

    def fake_run(cmd: list[str], **_kwargs):
        out_dir = Path(cmd[cmd.index("-p") + 1])
        (out_dir / "plate.onnx").write_bytes(b"ok")
        return _completed(cmd)

    with pytest.raises(FileNotFoundError, match="best.pt"):
        collect_run.download_outputs("owner/slug/1", dest, "kaggle.exe", run_cmd=fake_run)


def test_collect_run_refuses_existing_dest(tmp_path: Path) -> None:
    archive = tmp_path / "data.zip"
    archive.write_bytes(b"zip")
    dest = tmp_path / "existing"
    dest.mkdir()
    with pytest.raises(FileExistsError):
        collect_run.collect_run(kernel="owner/slug/1", archive=archive, dest=dest)
