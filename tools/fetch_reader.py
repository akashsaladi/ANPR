"""Checksum-verified download helper for the FastPlateOCR CCT XS v2 ONNX reader."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

DEFAULT_URL = (
    "https://github.com/ankandrew/fast-plate-ocr/releases/download/arg-plates/cct_xs_v2_global.onnx"
)
DEFAULT_SHA256 = "8031afb5fdc6b4d80462c9d542f1284ebd2cfddf5dbacd62609848d7e2855f44"
DEFAULT_DEST = Path(__file__).resolve().parent.parent / "models" / "cct_xs_v2_global.onnx"
CHUNK_SIZE = 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, expected_sha256: str) -> bool:
    return path.is_file() and sha256_file(path).lower() == expected_sha256.lower()


def fetch_reader(
    dest: Path = DEFAULT_DEST,
    url: str = DEFAULT_URL,
    expected_sha256: str = DEFAULT_SHA256,
) -> str:
    """Ensure `dest` exists with the expected SHA-256 checksum.

    Never overwrites an existing file: returns ``"verified"`` if it already
    matches, or raises ``ValueError`` if its checksum differs.
    """
    dest = Path(dest)
    expected = expected_sha256.lower()

    if dest.exists():
        actual = sha256_file(dest)
        if actual.lower() != expected:
            raise ValueError(
                f"Existing file {dest} has unexpected SHA-256 {actual}; "
                f"expected {expected}. Refusing to overwrite."
            )
        return "verified"

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".part", dir=dest.parent)
        tmp_path = Path(tmp_name)
        digest = hashlib.sha256()
        with os.fdopen(fd, "wb") as out_fh, urllib.request.urlopen(url) as response:
            while chunk := response.read(CHUNK_SIZE):
                out_fh.write(chunk)
                digest.update(chunk)
        actual = digest.hexdigest()
        if actual.lower() != expected:
            raise ValueError(
                f"Downloaded file SHA-256 mismatch: got {actual}, expected {expected}."
            )
        tmp_path.replace(dest)
        tmp_path = None
        return "downloaded"
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download and verify FastPlateOCR CCT XS v2 ONNX reader model."
    )
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="Destination model path.")
    parser.add_argument("--url", default=DEFAULT_URL, help="Model download URL.")
    parser.add_argument("--sha256", default=DEFAULT_SHA256, help="Expected SHA-256 hex digest.")
    args = parser.parse_args(argv)

    try:
        status = fetch_reader(dest=args.dest, url=args.url, expected_sha256=args.sha256)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"OK ({status}): {args.dest} (sha256 verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
