"""One-shot local companion CLI to collect a finished Kaggle pilot run.

Polls ``kaggle kernels status`` with a bounded timeout, downloads outputs into
a new folder (without ``--force``) only on completion, verifies the 4 expected
artifacts, runs ``anpr.evaluate`` (and optional ``anpr.video``), and writes
aggregate metrics to ``DEST/evaluation.json`` without logging plate text.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_READER = REPO_ROOT / "models" / "cct_xs_v2_global.onnx"
EXPECTED_FILES = ("plate.onnx", "best.pt", "metrics.csv", "summary.json")

DEFAULT_WAIT_MINUTES = 90.0
POLL_INTERVAL_SECONDS = 60.0
STATUS_TIMEOUT_SECONDS = 60.0
OUTPUT_TIMEOUT_SECONDS = 600.0
EVALUATE_TIMEOUT_SECONDS = 600.0
VIDEO_TIMEOUT_SECONDS = 1800.0

COMPLETE_STATUS = "COMPLETE"
PENDING_STATUSES = frozenset({"QUEUED", "RUNNING"})
FAILURE_STATUSES = frozenset(
    {
        "ERROR",
        "FAILED",
        "CANCEL_REQUESTED",
        "CANCEL_ACKNOWLEDGED",
        "CANCELLED",
        "CANCELED",
    }
)
KNOWN_STATUSES = frozenset({COMPLETE_STATUS}) | PENDING_STATUSES | FAILURE_STATUSES

_KERNEL_REF_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/[1-9][0-9]*)?$")
_WORKER_STATUS_RE = re.compile(r"KernelWorkerStatus\.([A-Za-z_]+)", re.IGNORECASE)
_HAS_STATUS_RE = re.compile(r"""(?:has\s+status|status\s*[:=])\s*["']?([A-Za-z0-9_.-]+)["']?""", re.IGNORECASE)

RunCmd = Callable[..., subprocess.CompletedProcess[str]]


def validate_kernel_ref(kernel: str) -> str:
    """Validate an ``owner/slug`` or ``owner/slug/version`` Kaggle kernel ref."""
    cleaned = kernel.strip()
    if not _KERNEL_REF_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid kernel reference: {kernel!r}")
    return cleaned


def find_kaggle_cli(python_executable: str | Path | None = None) -> str:
    """Locate ``kaggle.exe`` / ``kaggle`` beside the Python interpreter or on PATH."""
    py_dir = Path(python_executable or sys.executable).parent
    for name in ("kaggle.exe", "kaggle"):
        candidate = py_dir / name
        if candidate.is_file():
            return str(candidate)
    found = shutil.which("kaggle")
    if found:
        return found
    raise FileNotFoundError("Could not locate kaggle CLI beside Python or on PATH.")


def parse_kernel_status(output: str) -> str:
    """Extract and normalize a Kaggle kernel worker status token."""
    match = _WORKER_STATUS_RE.search(output)
    if match:
        token = match.group(1).upper()
    else:
        match = _HAS_STATUS_RE.search(output)
        if not match:
            raise ValueError("Could not parse kernel status from kaggle CLI output.")
        token = match.group(1).rsplit(".", 1)[-1].upper()

    if token not in KNOWN_STATUSES:
        raise ValueError(f"Unrecognized kernel status: {token}")
    return token


def poll_until_complete(
    kernel: str,
    kaggle_cli: str,
    wait_minutes: float = DEFAULT_WAIT_MINUTES,
    *,
    poll_seconds: float = POLL_INTERVAL_SECONDS,
    status_timeout: float = STATUS_TIMEOUT_SECONDS,
    run_cmd: RunCmd = subprocess.run,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> str:
    """Poll ``kaggle kernels status`` until COMPLETE, or fail on error/cancel/timeout."""
    if wait_minutes <= 0:
        raise ValueError("wait_minutes must be > 0")
    if poll_seconds < 0:
        raise ValueError("poll_seconds must be >= 0")

    budget_seconds = wait_minutes * 60.0
    start = clock()
    deadline = start + budget_seconds
    last_state = "UNKNOWN"

    while True:
        remaining = deadline - clock()
        if remaining <= 0:
            raise TimeoutError(
                f"Timed out after {wait_minutes:g} minutes waiting for kernel (last state={last_state})."
            )
        call_timeout = max(0.001, min(status_timeout, remaining))
        try:
            proc = run_cmd(
                [kaggle_cli, "kernels", "status", kernel],
                capture_output=True,
                text=True,
                check=False,
                timeout=call_timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(
                f"kaggle kernels status timed out (last state={last_state})."
            ) from exc

        if proc.returncode != 0:
            raise RuntimeError(f"kaggle kernels status failed with exit code {proc.returncode}.")

        state = parse_kernel_status(f"{proc.stdout}\n{proc.stderr}")
        last_state = state
        elapsed = max(0.0, clock() - start)
        log(f"state={state} elapsed={elapsed:.0f}s/{budget_seconds:.0f}s")

        if state == COMPLETE_STATUS:
            return state
        if state in FAILURE_STATUSES:
            raise RuntimeError(f"Kernel terminated with state={state}.")

        remaining = deadline - clock()
        if remaining <= 0:
            raise TimeoutError(
                f"Timed out after {wait_minutes:g} minutes waiting for kernel (last state={last_state})."
            )
        sleep(min(poll_seconds, remaining))


def download_outputs(
    kernel: str,
    dest: Path,
    kaggle_cli: str,
    *,
    timeout: float = OUTPUT_TIMEOUT_SECONDS,
    run_cmd: RunCmd = subprocess.run,
) -> list[Path]:
    """Download Kaggle kernel outputs into a new folder without ``--force``."""
    if dest.exists():
        raise FileExistsError(f"Destination already exists: {dest}")
    dest.mkdir(parents=True, exist_ok=False)

    try:
        proc = run_cmd(
            [kaggle_cli, "kernels", "output", kernel, "-p", str(dest)],
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("kaggle kernels output timed out.") from exc

    if proc.returncode != 0:
        raise RuntimeError(f"kaggle kernels output failed with exit code {proc.returncode}.")

    paths = [dest / name for name in EXPECTED_FILES]
    missing = [p.name for p in paths if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise FileNotFoundError(f"Missing or empty expected artifacts in {dest}: {', '.join(missing)}")
    return paths


def run_evaluate(
    archive: Path,
    detector: Path,
    *,
    python_executable: str = sys.executable,
    cwd: Path = REPO_ROOT,
    timeout: float = EVALUATE_TIMEOUT_SECONDS,
    run_cmd: RunCmd = subprocess.run,
) -> dict[str, Any]:
    """Run ``python -m anpr.evaluate`` and parse its JSON aggregate output."""
    try:
        proc = run_cmd(
            [
                python_executable,
                "-m",
                "anpr.evaluate",
                "--archive",
                str(archive),
                "--detector",
                str(detector),
            ],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("anpr.evaluate timed out.") from exc

    if proc.returncode != 0:
        raise RuntimeError(f"anpr.evaluate failed with exit code {proc.returncode}.")

    data = json.loads(proc.stdout.strip())
    if not isinstance(data, dict):
        raise ValueError("anpr.evaluate did not emit a JSON object.")
    return data


def summarize_review_jsonl(jsonl_path: Path) -> dict[str, Any]:
    """Count review track statuses from JSONL without reading or exposing plate text."""
    total = 0
    review = 0
    unreadable = 0
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            record = json.loads(raw)
            total += 1
            status = record.get("status")
            if status == "review":
                review += 1
            elif status == "unreadable":
                unreadable += 1
    return {
        "output": jsonl_path.name,
        "tracks_total": total,
        "tracks_review": review,
        "tracks_unreadable": unreadable,
    }


def run_video(
    video: Path,
    detector: Path,
    reader: Path,
    output_jsonl: Path,
    *,
    python_executable: str = sys.executable,
    cwd: Path = REPO_ROOT,
    timeout: float = VIDEO_TIMEOUT_SECONDS,
    run_cmd: RunCmd = subprocess.run,
) -> dict[str, Any]:
    """Run ``python -m anpr.video`` and return safe count-only aggregates."""
    if output_jsonl.exists():
        raise FileExistsError(f"Review output already exists: {output_jsonl}")

    try:
        proc = run_cmd(
            [
                python_executable,
                "-m",
                "anpr.video",
                str(video),
                "--detector",
                str(detector),
                "--reader",
                str(reader),
                "--output",
                str(output_jsonl),
            ],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("anpr.video timed out.") from exc

    if proc.returncode != 0:
        raise RuntimeError(f"anpr.video failed with exit code {proc.returncode}.")
    if not output_jsonl.is_file():
        raise FileNotFoundError(f"Expected review output not found: {output_jsonl}")
    return summarize_review_jsonl(output_jsonl)


def format_console_summary(report: dict[str, Any]) -> str:
    """Format aggregate-only metrics for console output (never includes plate text)."""
    ev = report["evaluate"]
    parts = [
        f"split={ev.get('split')}",
        f"images={ev.get('images')}",
        f"tp={ev.get('tp')}",
        f"fp={ev.get('fp')}",
        f"fn={ev.get('fn')}",
        f"precision={ev.get('precision', 0.0):.4f}",
        f"recall={ev.get('recall', 0.0):.4f}",
    ]
    if "video" in report:
        vid = report["video"]
        parts.append(
            f"tracks={vid['tracks_total']}(review={vid['tracks_review']},unreadable={vid['tracks_unreadable']})"
        )
    return "DONE: " + " ".join(parts)


def collect_run(
    *,
    kernel: str,
    archive: Path,
    dest: Path,
    video: Path | None = None,
    reader: Path = DEFAULT_READER,
    wait_minutes: float = DEFAULT_WAIT_MINUTES,
    poll_seconds: float = POLL_INTERVAL_SECONDS,
    python_executable: str = sys.executable,
    run_cmd: RunCmd = subprocess.run,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Poll Kaggle job, download verified outputs, evaluate, and save JSON summary."""
    kernel = validate_kernel_ref(kernel)
    if wait_minutes <= 0:
        raise ValueError("wait_minutes must be > 0")
    archive = Path(archive).resolve()
    dest = Path(dest).resolve()
    reader = Path(reader).resolve()
    if video is not None:
        video = Path(video).resolve()
    if not archive.is_file():
        raise FileNotFoundError(f"Archive not found: {archive}")
    if dest.exists():
        raise FileExistsError(f"Destination already exists: {dest}")
    if video is not None:
        if not video.is_file():
            raise FileNotFoundError(f"Video not found: {video}")
        if not reader.is_file():
            raise FileNotFoundError(f"Reader model not found: {reader}")

    kaggle_cli = find_kaggle_cli(python_executable)

    poll_until_complete(
        kernel,
        kaggle_cli,
        wait_minutes=wait_minutes,
        poll_seconds=poll_seconds,
        run_cmd=run_cmd,
        clock=clock,
        sleep=sleep,
        log=log,
    )

    download_outputs(kernel, dest, kaggle_cli, run_cmd=run_cmd)
    detector = dest / "plate.onnx"
    eval_metrics = run_evaluate(
        archive,
        detector,
        python_executable=python_executable,
        run_cmd=run_cmd,
    )

    report: dict[str, Any] = {
        "kernel": kernel,
        "evaluate": eval_metrics,
    }
    if video is not None:
        report["video"] = run_video(
            video,
            detector,
            reader,
            dest / "review.jsonl",
            python_executable=python_executable,
            run_cmd=run_cmd,
        )

    eval_path = dest / "evaluation.json"
    with eval_path.open("x", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
        fh.write("\n")

    log(format_console_summary(report))
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect a queued Kaggle training run, verify artifacts, and evaluate locally."
    )
    parser.add_argument("--kernel", required=True, help="Kaggle kernel ref (owner/slug/version).")
    parser.add_argument("--archive", type=Path, required=True, help="Local dataset zip archive.")
    parser.add_argument("--dest", type=Path, required=True, help="New destination directory.")
    parser.add_argument("--video", type=Path, default=None, help="Optional local video path.")
    parser.add_argument(
        "--wait-minutes",
        type=float,
        default=DEFAULT_WAIT_MINUTES,
        help="Maximum minutes to poll before timing out (default: 90).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        collect_run(
            kernel=args.kernel,
            archive=args.archive,
            dest=args.dest,
            video=args.video,
            wait_minutes=args.wait_minutes,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
