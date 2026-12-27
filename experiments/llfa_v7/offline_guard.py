"""Process-level network blocker and atomic file writer for LLFA V7."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import socket
import tempfile
import urllib.request


class OfflineAccessError(RuntimeError):
    """Raised when any code path attempts network I/O while --offline is active."""


@contextmanager
def enforce_offline(enabled: bool = True):
    """Block socket connections and urllib requests when enabled=True."""
    if not enabled:
        yield
        return

    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex
    orig_create_conn = socket.create_connection
    orig_urlopen = urllib.request.urlopen

    def _blocked(*args, **kwargs):
        raise OfflineAccessError(
            "Network access is disabled in --offline mode. "
            "Use cached datasets via --data-dir or run large-v7 online first."
        )

    socket.socket.connect = _blocked  # type: ignore[assignment]
    socket.socket.connect_ex = _blocked  # type: ignore[assignment]
    socket.create_connection = _blocked  # type: ignore[assignment]
    urllib.request.urlopen = _blocked  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.socket.connect = orig_connect  # type: ignore[assignment]
        socket.socket.connect_ex = orig_connect_ex  # type: ignore[assignment]
        socket.create_connection = orig_create_conn  # type: ignore[assignment]
        urllib.request.urlopen = orig_urlopen  # type: ignore[assignment]


def prepare_fresh_output_dir(out_dir: Path, allow_resume: bool = False) -> Path:
    """Create a fresh output directory, refusing to overwrite an existing directory unless allow_resume=True."""
    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        if not allow_resume:
            raise FileExistsError(
                f"Output directory already exists and overwrite is refused by default: {out_dir}"
            )
    else:
        out_dir.mkdir(parents=True, exist_ok=False)
    return out_dir


def atomic_write_bytes(dest: Path, data: bytes) -> str:
    """Write bytes to a sibling temporary file and atomically replace dest; return SHA-256 hex digest."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(data).hexdigest()
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp_path), str(dest))
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return digest


def atomic_write_text(dest: Path, text: str) -> str:
    """Write UTF-8 LF text atomically and return SHA-256 hex digest."""
    normalized = text.replace("\r\n", "\n")
    return atomic_write_bytes(dest, normalized.encode("utf-8"))


def atomic_write_json(dest: Path, payload: dict) -> str:
    """Write canonical UTF-8 JSON atomically and return SHA-256 hex digest."""
    text = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    return atomic_write_text(dest, text)
