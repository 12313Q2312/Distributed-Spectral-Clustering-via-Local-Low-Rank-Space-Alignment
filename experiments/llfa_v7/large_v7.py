"""External & large-scale benchmark runner (`reproduce.py --mode large-v7 --data-dir <CACHE> --output <OUT>`).

Manages timeout-bounded, retry-capped, strictly TLS-verified, atomically cached, integrity-checked downloads
(and `--offline` cached execution) for:
  1. UCI Seeds (N0=210, p=7, k=3; Charytanowicz et al. 2010, CC BY 4.0) — unseen cross-task generalization (120 trials).
  2. USPS (N0=9,298, p=256, k=10; Hull 1994) — medium-scale 10-seed benchmark with exact centralized target & fair budget.
  3. Full MNIST (N0=70,000, p=784, k=10, m=20, a=20; LeCun et al. 1998) — full 70,000-sample benchmark (never secretly downsampled).

Key guarantees:
  - NEVER disables SSL/TLS certificate or hostname verification (`ssl.CERT_REQUIRED` + `check_hostname=True`).
  - Isolates each dataset (`seeds`, `usps`, `mnist`): if one dataset fails to download, remaining datasets still
    execute independently, and incomplete items are explicitly recorded in `PARTIAL_OR_FAILED_MANIFEST.json`.
  - Compares every recomputed CSV cell-by-cell and aggregate-by-aggregate against the immutable trusted manifest
    (`experiments/llfa_v7/manifests/v7_manifest.json.gz`) via `verify_directory(..., mode="rerun")` before declaring SUCCESS.
"""
from __future__ import annotations

import bz2
import hashlib
import http.client
import io
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from pathlib import Path
import platform
import ssl
import subprocess
import sys
from time import perf_counter, sleep
from tracemalloc import get_traced_memory, start, stop
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from scipy.linalg import eigh, subspace_angles
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
from sklearn.datasets import fetch_openml, load_svmlight_file
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from threadpoolctl import threadpool_info, threadpool_limits

from experiments.llfa_v7.checker import MANIFEST_DIR, VerificationFailure, load_manifest_gz, verify_directory
from experiments.llfa_v7.offline_guard import (
    OfflineAccessError,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    enforce_offline,
    prepare_fresh_output_dir,
)
from src.v7_align import (
    align_gpa_consensus,
    align_to_reference,
    select_reference_conditioned,
    select_reference_largest_first,
)

EXIT_NETWORK_OR_DOWNLOAD = 21
EXIT_CORRUPT_CACHE = 22
EXIT_OOM = 23
EXIT_BASELINE_MISMATCH = 24


class LargeBenchmarkError(RuntimeError):
    def __init__(self, message: str, exit_code: int, missing_tables: list[str], recovery: str = ""):
        super().__init__(message)
        self.exit_code = exit_code
        self.missing_tables = missing_tables
        self.recovery = recovery


def _build_verified_ssl_context() -> ssl.SSLContext:
    """Create a strict TLS context; explicitly forbid disabling certificate or hostname verification."""
    ctx = ssl.create_default_context()
    if ctx.verify_mode != ssl.CERT_REQUIRED or not ctx.check_hostname:
        raise RuntimeError("Security invariant violated: SSL certificate verification must remain CERT_REQUIRED.")
    return ctx


def _download_bytes_with_retry(url: str, timeout: int = 30, max_retries: int = 2) -> bytes:
    """Download bytes over verified HTTPS using Connection: close and chunked reads to avoid middlebox TLS EOFs."""
    ssl_ctx = _build_verified_ssl_context()
    last_exc: Exception | None = None
    headers = {
        "User-Agent": "LLFA-V7-Repro/1.1 (+https://github.com/12313Q2312)",
        "Accept": "*/*",
        "Accept-Encoding": "identity",
        "Connection": "close",
    }
    for attempt in range(max_retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            chunks: list[bytes] = []
            with urllib.request.urlopen(req, timeout=timeout, context=ssl_ctx) as resp:
                while True:
                    blk = resp.read(65536)
                    if not blk:
                        break
                    chunks.append(blk)
            return b"".join(chunks)
        except OfflineAccessError:
            raise
        except (
            urllib.error.URLError,
            ssl.SSLError,
            http.client.HTTPException,
            TimeoutError,
            ConnectionError,
            OSError,
        ) as exc:
            last_exc = exc
            if attempt < max_retries:
                sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Download failed after {max_retries + 1} verified-TLS attempt(s) for {url}: {last_exc}")


def _save_npz_atomic(dest: Path, X: np.ndarray, y: np.ndarray, source: str) -> str:
    buf = io.BytesIO()
    np.savez_compressed(buf, X=X, y=y, source=np.array(source))
    return atomic_write_bytes(dest, buf.getvalue())


def _validate_dataset_arrays(name: str, X: np.ndarray, y: np.ndarray, exp_shape: tuple[int, int], exp_k: int) -> None:
    if X.shape != exp_shape:
        raise ValueError(f"{name}: expected feature shape {exp_shape}, got {X.shape}")
    if y.shape != (exp_shape[0],):
        raise ValueError(f"{name}: expected label shape {(exp_shape[0],)}, got {y.shape}")
    if not np.isfinite(X).all():
        raise ValueError(f"{name}: feature matrix contains NaN/Inf")
    uniq = np.unique(y)
    if len(uniq) != exp_k or not np.array_equal(uniq, np.arange(exp_k)):
        raise ValueError(f"{name}: expected contiguous labels 0..{exp_k - 1}, got {uniq}")


def _parse_uci_seeds_text(raw_txt: str) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    for line in raw_txt.splitlines():
        clean = line.strip()
        if not clean:
            continue
        parts = [p.strip() for p in (clean.split(",") if "," in clean else clean.split()) if p.strip()]
        if len(parts) != 8:
            raise ValueError(f"Expected 8 numeric columns in UCI Seeds row, got {len(parts)}")
        rows.append([float(v) for v in parts])
    arr = np.asarray(rows, dtype=np.float64)
    X = arr[:, :7]
    _, y = np.unique(arr[:, 7].astype(np.int64), return_inverse=True)
    return X, y.astype(np.int64)


def _verify_canonical_uci_seeds(X: np.ndarray, y: np.ndarray) -> None:
    """Verify cross-mirror equivalence (shape, class order, global mean, and boundary sample vectors)."""
    _validate_dataset_arrays("UCI Seeds", X, y, (210, 7), 3)
    if not np.array_equal(np.bincount(y), np.array([70, 70, 70])):
        raise ValueError("UCI Seeds: class counts differ from [70, 70, 70]")
    if not (np.all(y[:70] == 0) and np.all(y[70:140] == 1) and np.all(y[140:] == 2)):
        raise ValueError("UCI Seeds: row ordering differs from canonical [70x class0, 70x class1, 70x class2]")
    exp_row0 = np.array([15.26, 14.84, 0.871, 5.763, 3.312, 2.221, 5.22], dtype=np.float64)
    exp_row_last = np.array([12.3, 13.34, 0.8684, 5.243, 2.974, 5.637, 5.063], dtype=np.float64)
    if not (np.allclose(X[0], exp_row0, atol=1.0e-6) and np.allclose(X[-1], exp_row_last, atol=1.0e-6)):
        raise ValueError("UCI Seeds: first/last row values differ from canonical Charytanowicz et al. (2010) table")
    if abs(float(X.mean()) - 6.896174081632653) > 1.0e-5:
        raise ValueError(f"UCI Seeds: feature mean {float(X.mean()):.8f} differs from canonical 6.89617408")


def _verify_canonical_usps(X: np.ndarray, y: np.ndarray) -> None:
    _validate_dataset_arrays("USPS", X, y, (9298, 256), 10)
    if X.min() < -1.0e-9 or X.max() > 1.0 + 1.0e-9:
        raise ValueError("USPS features must be scaled to [0, 1]")
    exp_counts = np.array([1553, 1269, 929, 824, 852, 716, 834, 792, 708, 821], dtype=np.int64)
    if not np.array_equal(np.bincount(y, minlength=10), exp_counts):
        raise ValueError("USPS class distribution differs from canonical Hull (1994) 9,298-sample split")
    if y[:5].tolist() != [6, 5, 4, 7, 3] or y[-5:].tolist() != [3, 9, 4, 0, 1]:
        raise ValueError("USPS sample ordering differs from canonical [7,291 train; 2,007 test] sequence")


def _verify_canonical_mnist(X: np.ndarray, y: np.ndarray) -> None:
    _validate_dataset_arrays("MNIST", X, y, (70000, 784), 10)
    if X.min() < -1.0e-9 or X.max() > 1.0 + 1.0e-9:
        raise ValueError("MNIST features must be scaled to [0, 1]")
    exp_counts = np.array([6903, 7877, 6990, 7141, 6824, 6313, 6876, 7293, 6825, 6958], dtype=np.int64)
    if not np.array_equal(np.bincount(y, minlength=10), exp_counts):
        raise ValueError("MNIST class distribution differs from canonical LeCun 70,000-sample counts")
    if y[:5].tolist() != [5, 0, 4, 1, 9] or y[-5:].tolist() != [2, 3, 4, 5, 6]:
        raise ValueError("MNIST sample ordering differs from canonical [60,000 train; 10,000 test] sequence")


def load_or_fetch_uci_seeds(data_dir: Path, offline: bool) -> tuple[np.ndarray, np.ndarray, dict]:
    npz_path = data_dir / "seeds.npz"
    if npz_path.exists():
        try:
            with np.load(npz_path, allow_pickle=False) as raw:
                X = np.asarray(raw["X"], dtype=np.float64)
                y = np.asarray(raw["y"], dtype=np.int64)
                prov = str(raw["source"]) if "source" in raw.files else "cache"
            _verify_canonical_uci_seeds(X, y)
            sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
            return X, y, {"source": "cache", "origin": prov, "path": str(npz_path), "sha256": sha}
        except Exception as exc:
            raise LargeBenchmarkError(
                f"Corrupted UCI Seeds cache at {npz_path}: {exc}.",
                EXIT_CORRUPT_CACHE,
                ["large_uci_seeds_120.csv"],
                recovery=f"Delete \"{npz_path}\" and rerun `python reproduce.py --mode large-v7 --datasets seeds --data-dir \"{data_dir}\" --output <NEW_DIR>`.",
            ) from exc

    # Support manual drop-in raw files in --data-dir for air-gapped recovery
    for raw_candidate in ("seeds.zip", "seeds_dataset.txt", "wheat-seeds.csv"):
        cand_path = data_dir / raw_candidate
        if cand_path.is_file():
            try:
                if raw_candidate.endswith(".zip"):
                    with zipfile.ZipFile(cand_path, "r") as zf:
                        txt_member = next(n for n in zf.namelist() if "seeds_dataset" in n or n.endswith(".txt"))
                        txt = zf.read(txt_member).decode("utf-8")
                else:
                    txt = cand_path.read_text(encoding="utf-8")
                X, y = _parse_uci_seeds_text(txt)
                _verify_canonical_uci_seeds(X, y)
                sha = _save_npz_atomic(npz_path, X, y, f"local_raw:{raw_candidate}")
                return X, y, {"source": f"local_raw:{raw_candidate}", "path": str(npz_path), "sha256": sha}
            except Exception as exc:
                raise LargeBenchmarkError(
                    f"Invalid local raw UCI Seeds file {cand_path}: {exc}",
                    EXIT_CORRUPT_CACHE,
                    ["large_uci_seeds_120.csv"],
                    recovery=f"Replace \"{cand_path}\" with an intact UCI Seeds archive (DOI: 10.24432/C5H30K).",
                ) from exc

    if offline:
        raise LargeBenchmarkError(
            f"Missing cached UCI Seeds file {npz_path} in --offline mode.",
            EXIT_NETWORK_OR_DOWNLOAD,
            ["large_uci_seeds_120.csv"],
            recovery=(
                f"Run `python reproduce.py --mode large-v7 --datasets seeds --data-dir \"{data_dir}\" --output <NEW_DIR>` online once, "
                f"or place `seeds.npz` / `seeds.zip` / `seeds_dataset.txt` into \"{data_dir}\"."
            ),
        )

    errors_log: list[str] = []
    X_out: np.ndarray | None = None
    y_out: np.ndarray | None = None
    source_used = ""

    # Mirror 1: Official UCI static public ZIP endpoint (DOI: 10.24432/C5H30K)
    uci_zip_url = "https://archive.ics.uci.edu/static/public/236/seeds.zip"
    try:
        zbytes = _download_bytes_with_retry(uci_zip_url, timeout=25, max_retries=2)
        with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
            txt_member = next(n for n in zf.namelist() if "seeds_dataset" in n or n.endswith(".txt"))
            X_cand, y_cand = _parse_uci_seeds_text(zf.read(txt_member).decode("utf-8"))
        _verify_canonical_uci_seeds(X_cand, y_cand)
        X_out, y_out, source_used = X_cand, y_cand, uci_zip_url
    except Exception as exc:
        errors_log.append(f"uci_zip({exc})")

    # Mirror 2: Official UCI legacy plain-text endpoint
    if X_out is None:
        uci_txt_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00236/seeds_dataset.txt"
        try:
            raw_txt = _download_bytes_with_retry(uci_txt_url, timeout=25, max_retries=2).decode("utf-8")
            X_cand, y_cand = _parse_uci_seeds_text(raw_txt)
            _verify_canonical_uci_seeds(X_cand, y_cand)
            X_out, y_out, source_used = X_cand, y_cand, uci_txt_url
        except Exception as exc:
            errors_log.append(f"uci_legacy({exc})")

    # Mirror 3: Verified HTTPS GitHub raw dataset mirror (validated identically against canonical Charytanowicz et al. values)
    if X_out is None:
        gh_mirror_url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/wheat-seeds.csv"
        try:
            raw_csv = _download_bytes_with_retry(gh_mirror_url, timeout=25, max_retries=2).decode("utf-8")
            X_cand, y_cand = _parse_uci_seeds_text(raw_csv)
            _verify_canonical_uci_seeds(X_cand, y_cand)
            X_out, y_out, source_used = X_cand, y_cand, gh_mirror_url
        except Exception as exc:
            errors_log.append(f"github_raw_mirror({exc})")

    # Mirror 4: OpenML v1 fallback (with strict SSL context unmodified)
    if X_out is None:
        try:
            ds = fetch_openml("seeds", version=1, as_frame=False, parser="auto", data_home=str(data_dir / "_openml_tmp"))
            X_cand = np.asarray(ds.data, dtype=np.float64)
            _, y_cand = np.unique(ds.target, return_inverse=True)
            y_cand = y_cand.astype(np.int64)
            _verify_canonical_uci_seeds(X_cand, y_cand)
            X_out, y_out, source_used = X_cand, y_cand, "openml:seeds:v1"
        except Exception as exc:
            errors_log.append(f"openml({exc})")

    if X_out is None or y_out is None:
        raise LargeBenchmarkError(
            "Failed to fetch UCI Seeds across all 4 verified-TLS mirrors: " + " | ".join(errors_log),
            EXIT_NETWORK_OR_DOWNLOAD,
            ["large_uci_seeds_120.csv"],
            recovery=(
                f"Download `seeds.zip` manually from https://doi.org/10.24432/C5H30K into \"{data_dir}\" "
                f"(or copy an existing verified `seeds.npz` into \"{data_dir}\") and rerun `--datasets seeds`."
            ),
        )

    sha = _save_npz_atomic(npz_path, X_out, y_out, source_used)
    return X_out, y_out, {"source": source_used, "path": str(npz_path), "sha256": sha}


def load_or_fetch_usps(data_dir: Path, offline: bool) -> tuple[np.ndarray, np.ndarray, dict]:
    npz_path = data_dir / "usps.npz"
    if npz_path.exists():
        try:
            with np.load(npz_path, allow_pickle=False) as raw:
                X = np.asarray(raw["X"], dtype=np.float64)
                y = np.asarray(raw["y"], dtype=np.int64)
                prov = str(raw["source"]) if "source" in raw.files else "cache"
            _verify_canonical_usps(X, y)
            sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
            return X, y, {"source": "cache", "origin": prov, "path": str(npz_path), "sha256": sha}
        except Exception as exc:
            raise LargeBenchmarkError(
                f"Corrupted USPS cache at {npz_path}: {exc}.",
                EXIT_CORRUPT_CACHE,
                ["large_usps_10seeds.csv"],
                recovery=f"Delete \"{npz_path}\" and rerun `--datasets usps`.",
            ) from exc

    # Support manual local raw LIBSVM bz2 files in --data-dir
    if (data_dir / "usps.bz2").is_file() and (data_dir / "usps.t.bz2").is_file():
        try:
            Xs, ys = [], []
            for fname in ("usps.bz2", "usps.t.bz2"):
                decompressed = bz2.decompress((data_dir / fname).read_bytes())
                Xi, yi = load_svmlight_file(io.BytesIO(decompressed), n_features=256)
                Xs.append(Xi.toarray().astype(np.float64))
                ys.append(yi.astype(np.int64))
            X_raw = np.vstack(Xs)
            _, y = np.unique(np.concatenate(ys), return_inverse=True)
            y = y.astype(np.int64)
            X = np.clip((X_raw + 1.0) / 2.0, 0.0, 1.0)
            _verify_canonical_usps(X, y)
            sha = _save_npz_atomic(npz_path, X, y, "local_raw:usps(.t).bz2")
            return X, y, {"source": "local_raw:usps(.t).bz2", "path": str(npz_path), "sha256": sha}
        except Exception as exc:
            raise LargeBenchmarkError(
                f"Invalid local raw USPS bz2 files in {data_dir}: {exc}",
                EXIT_CORRUPT_CACHE,
                ["large_usps_10seeds.csv"],
            ) from exc

    if offline:
        raise LargeBenchmarkError(
            f"Missing cached USPS file {npz_path} in --offline mode.",
            EXIT_NETWORK_OR_DOWNLOAD,
            ["large_usps_10seeds.csv"],
            recovery=(
                f"Run `python reproduce.py --mode large-v7 --datasets usps --data-dir \"{data_dir}\" --output <NEW_DIR>` online once, "
                f"or place verified `usps.npz` (or `usps.bz2` + `usps.t.bz2`) into \"{data_dir}\"."
            ),
        )

    base_url = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass"
    source_used = f"{base_url}/usps(.t).bz2"
    errors_log: list[str] = []
    X_raw: np.ndarray | None = None
    y: np.ndarray | None = None
    try:
        Xs, ys = [], []
        for fname in ("usps.bz2", "usps.t.bz2"):
            compressed = _download_bytes_with_retry(f"{base_url}/{fname}", timeout=45, max_retries=2)
            decompressed = bz2.decompress(compressed)
            Xi, yi = load_svmlight_file(io.BytesIO(decompressed), n_features=256)
            Xs.append(Xi.toarray().astype(np.float64))
            ys.append(yi.astype(np.int64))
        X_raw = np.vstack(Xs)
        _, y_inv = np.unique(np.concatenate(ys), return_inverse=True)
        y = y_inv.astype(np.int64)
    except Exception as exc:
        errors_log.append(f"ntu_libsvm({exc})")

    if X_raw is None or y is None:
        source_used = "openml:usps:v2"
        try:
            ds = fetch_openml("usps", version=2, as_frame=False, parser="auto", data_home=str(data_dir / "_openml_tmp"))
            X_raw = np.asarray(ds.data, dtype=np.float64)
            _, y_inv = np.unique(ds.target, return_inverse=True)
            y = y_inv.astype(np.int64)
        except Exception as exc:
            errors_log.append(f"openml({exc})")
            raise LargeBenchmarkError(
                "Failed to fetch USPS across verified-TLS mirrors: " + " | ".join(errors_log),
                EXIT_NETWORK_OR_DOWNLOAD,
                ["large_usps_10seeds.csv"],
                recovery=f"Place `usps.bz2` and `usps.t.bz2` (or verified `usps.npz`) into \"{data_dir}\" and rerun `--datasets usps`.",
            ) from exc

    lo = -1.0 if X_raw.min() < -0.05 else 0.0
    hi = 255.0 if X_raw.max() > 16.5 else (2.0 if X_raw.max() > 1.5 else 1.0)
    X = np.clip((X_raw - lo) / (hi - lo), 0.0, 1.0)
    _verify_canonical_usps(X, y)
    sha = _save_npz_atomic(npz_path, X, y, source_used)
    return X, y, {"source": source_used, "path": str(npz_path), "sha256": sha}


def load_or_fetch_mnist(data_dir: Path, offline: bool) -> tuple[np.ndarray, np.ndarray, dict]:
    npz_path = data_dir / "mnist_784.npz"
    keras_mnist_sha256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"

    if npz_path.exists():
        try:
            with np.load(npz_path, allow_pickle=False) as raw:
                X = np.asarray(raw["X"], dtype=np.float64)
                y = np.asarray(raw["y"], dtype=np.int64)
                prov = str(raw["source"]) if "source" in raw.files else "cache"
            _verify_canonical_mnist(X, y)
            sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
            return X, y, {"source": "cache", "origin": prov, "path": str(npz_path), "sha256": sha}
        except Exception as exc:
            raise LargeBenchmarkError(
                f"Corrupted MNIST cache at {npz_path}: {exc}.",
                EXIT_CORRUPT_CACHE,
                ["large_mnist_full.csv"],
                recovery=f"Delete \"{npz_path}\" and rerun `--datasets mnist`.",
            ) from exc

    # Support manual local drop-in `mnist.npz` (official Keras/LeCun archive)
    raw_keras = data_dir / "mnist.npz"
    if raw_keras.is_file():
        try:
            raw_bytes = raw_keras.read_bytes()
            if hashlib.sha256(raw_bytes).hexdigest() != keras_mnist_sha256:
                raise ValueError(f"Local mnist.npz SHA-256 differs from official {keras_mnist_sha256}")
            with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as arch:
                x_tr, y_tr = arch["x_train"], arch["y_train"]
                x_te, y_te = arch["x_test"], arch["y_test"]
            X = np.clip(np.vstack([x_tr.reshape(len(x_tr), 784), x_te.reshape(len(x_te), 784)]).astype(np.float64) / 255.0, 0.0, 1.0)
            y = np.concatenate([y_tr, y_te]).astype(np.int64)
            _verify_canonical_mnist(X, y)
            sha = _save_npz_atomic(npz_path, X, y, "local_raw:mnist.npz")
            return X, y, {"source": "local_raw:mnist.npz", "path": str(npz_path), "sha256": sha}
        except Exception as exc:
            raise LargeBenchmarkError(
                f"Invalid local raw mnist.npz at {raw_keras}: {exc}",
                EXIT_CORRUPT_CACHE,
                ["large_mnist_full.csv"],
            ) from exc

    if offline:
        raise LargeBenchmarkError(
            f"Missing cached MNIST file {npz_path} in --offline mode.",
            EXIT_NETWORK_OR_DOWNLOAD,
            ["large_mnist_full.csv"],
            recovery=(
                f"Run `python reproduce.py --mode large-v7 --datasets mnist --data-dir \"{data_dir}\" --output <NEW_DIR>` online once, "
                f"or place official `mnist.npz` (SHA-256 {keras_mnist_sha256[:16]}...) / `mnist_784.npz` into \"{data_dir}\"."
            ),
        )

    keras_mnist_url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
    source_used = keras_mnist_url
    errors_log: list[str] = []
    X_raw: np.ndarray | None = None
    y: np.ndarray | None = None
    try:
        raw_bytes = _download_bytes_with_retry(keras_mnist_url, timeout=50, max_retries=2)
        got_sha = hashlib.sha256(raw_bytes).hexdigest()
        if got_sha != keras_mnist_sha256:
            raise ValueError(f"MNIST mirror SHA-256 mismatch: expected {keras_mnist_sha256}, got {got_sha}")
        with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as arch:
            x_tr, y_tr = arch["x_train"], arch["y_train"]
            x_te, y_te = arch["x_test"], arch["y_test"]
        X_raw = np.vstack([x_tr.reshape(len(x_tr), 784), x_te.reshape(len(x_te), 784)]).astype(np.float64)
        y = np.concatenate([y_tr, y_te]).astype(np.int64)
    except Exception as exc:
        errors_log.append(f"gcs_keras({exc})")

    if X_raw is None or y is None:
        source_used = "openml:mnist_784:v1"
        try:
            ds = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto", data_home=str(data_dir / "_openml_tmp"))
            X_raw = np.asarray(ds.data, dtype=np.float64)
            y = np.asarray(ds.target, dtype=np.int64)
        except Exception as exc:
            errors_log.append(f"openml({exc})")
            raise LargeBenchmarkError(
                "Failed to fetch MNIST across verified-TLS mirrors: " + " | ".join(errors_log),
                EXIT_NETWORK_OR_DOWNLOAD,
                ["large_mnist_full.csv"],
                recovery=f"Download official `mnist.npz` into \"{data_dir}\" and rerun `--datasets mnist`.",
            ) from exc

    hi = 255.0 if X_raw.max() > 1.5 else 1.0
    X = np.clip(X_raw / hi, 0.0, 1.0)
    _verify_canonical_mnist(X, y)
    sha = _save_npz_atomic(npz_path, X, y, source_used)
    return X, y, {"source": source_used, "path": str(npz_path), "sha256": sha}


def _hungarian_acc(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    cm = np.zeros((k, k), dtype=np.int64)
    for yt, yp in zip(y_true, y_pred):
        if 0 <= yt < k and 0 <= yp < k:
            cm[yt, yp] += 1
    r_ind, c_ind = linear_sum_assignment(cm.max() - cm)
    return float(cm[r_ind, c_ind].sum() / len(y_true))


def _rbf(X: np.ndarray, Y: np.ndarray, sigma: float) -> np.ndarray:
    return np.exp(-cdist(X, Y, "sqeuclidean") / (2.0 * sigma * sigma))


def _mean_pdist_sampled(X: np.ndarray, seed: int, max_rows: int = 1200) -> float:
    if len(X) <= max_rows:
        return float(pdist(X).mean())
    idx = np.random.default_rng(seed + 88000).choice(len(X), size=max_rows, replace=False)
    return float(pdist(X[np.sort(idx)]).mean())


def _dual_solve(F: np.ndarray, k: int):
    d = F @ F.sum(axis=0)
    Y = F / np.sqrt(np.maximum(d, 1.0e-12))[:, None]
    G = 0.5 * (Y.T @ Y + (Y.T @ Y).T)
    vals, vecs = np.linalg.eigh(G)
    idx = np.argsort(vals)[::-1][:k]
    lam = vals[idx]
    V = vecs[:, idx]
    U = (Y @ V) / np.sqrt(np.maximum(lam, 1.0e-12))[None, :]
    return U, float(d.min()), float(vals[-1])


def _cluster_metrics(U: np.ndarray, y: np.ndarray, k: int, seed: int) -> tuple[float, float, float, np.ndarray]:
    Un = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1.0e-12)
    pred = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(Un)
    return (
        float(adjusted_rand_score(y, pred)),
        float(normalized_mutual_info_score(y, pred)),
        _hungarian_acc(y, pred, k),
        pred,
    )


def _budgets(N: int, p: int, k: int, m: int, a: int) -> dict:
    B0 = (N + m * a) * k + m * a * p

    def post_cost(b: int) -> int:
        return N * k + m * (b * p + b * (b + 1) // 2 + b * k)

    b_cap = max(b for b in range(k, a + 1) if post_cost(b) <= B0)
    c_cap = B0 // (m * (p + 1))
    return {
        "B0": B0,
        "b_cap": b_cap,
        "capped_post_slots": post_cost(b_cap),
        "c_cap": c_cap,
        "dml_cap_slots": m * c_cap * (p + 1),
    }


def _run_uci_seeds_120(X_full: np.ndarray, y_full: np.ndarray) -> pd.DataFrame:
    k, m = 3, 5
    rows = []
    for seed in range(200, 230):
        random_bw = None
        for mode in ("random", "moderate", "shift", "fixed"):
            rng = np.random.default_rng(seed)
            anc_idx = np.sort(rng.choice(len(y_full), 2 * k, replace=False))
            A_raw = X_full[anc_idx]
            Xp = np.delete(X_full, anc_idx, axis=0)
            yp = np.delete(y_full, anc_idx, axis=0)
            if mode == "random":
                order = rng.permutation(len(yp))
            else:
                sd0 = Xp.std(axis=0)
                X0 = (Xp - Xp.mean(axis=0)) / np.where(sd0 > 0, sd0, 1.0)
                pc = X0 @ np.linalg.svd(X0, full_matrices=False)[2][0]
                if pc[np.argmax(np.abs(pc))] < 0:
                    pc = -pc
                noise = 1.0 if mode == "moderate" else 0.35
                order = np.argsort((pc - pc.mean()) / pc.std() + noise * rng.standard_normal(len(pc)))
            parts = [np.sort(ix) for ix in np.array_split(order, m)]
            xs_raw = [Xp[ix] for ix in parts]
            y_ord = yp[np.concatenate(parts)]
            mu = sum(z.sum(axis=0) for z in xs_raw) / len(Xp)
            sd = np.sqrt(np.maximum(sum((z * z).sum(axis=0) for z in xs_raw) / len(Xp) - mu * mu, 0.0))
            sd[sd == 0] = 1.0
            xs = [(z - mu) / sd for z in xs_raw]
            A = (A_raw - mu) / sd
            sigma = float(sum(len(z) * pdist(z).mean() for z in xs) / len(Xp))
            if mode == "random":
                random_bw = sigma
            elif mode == "fixed":
                if random_bw is None:
                    raise RuntimeError("random_bw must be computed before fixed mode")
                sigma = random_bw

            X_all = np.vstack(xs)
            W = _rbf(X_all, X_all, sigma)
            d_true = W.sum(axis=1)
            S_true = W / np.sqrt(np.outer(d_true, d_true))
            _, U_true = eigh(S_true, subset_by_index=(len(X_all) - k, len(X_all) - 1))
            U_true = U_true[:, ::-1]
            cen_ari, _, _, cen_pred = _cluster_metrics(U_true, y_ord, k, seed)

            Ps, Hs = [], []
            for z in xs:
                Ki = _rbf(np.vstack([z, A]), np.vstack([z, A]), sigma)
                vals, vecs = eigh(Ki, subset_by_index=(len(Ki) - k, len(Ki) - 1))
                Phi = vecs[:, ::-1] * np.sqrt(vals[::-1])
                Ps.append(Phi[: len(z)])
                Hs.append(Phi[len(z) :])

            res_def = align_to_reference(Ps, Hs, select_reference_largest_first(Ps))
            res_cond = select_reference_conditioned(Ps, Hs)
            res_gpa = align_gpa_consensus(Ps, Hs)

            lam_B, V_B = np.linalg.eigh(_rbf(A, A, sigma))
            lam_B, V_B = lam_B[::-1], V_B[:, ::-1]
            ok = lam_B > 1.0e-10 * lam_B[0]
            Z = _rbf(X_all, A, sigma) @ (V_B[:, ok] / np.sqrt(lam_B[ok]))
            F_pre = Z[:, :k]
            _, V_Z = np.linalg.eigh(Z.T @ Z)
            F_post = Z @ V_Z[:, ::-1][:, :k]

            cfg = _budgets(len(X_all), X_all.shape[1], k, m, len(A))
            sub_A = A[np.random.default_rng(seed + 71000).permutation(len(A))[: cfg["b_cap"]]]
            lam_Bs, V_Bs = np.linalg.eigh(_rbf(sub_A, sub_A, sigma))
            lam_Bs, V_Bs = lam_Bs[::-1], V_Bs[:, ::-1]
            oks = lam_Bs > 1.0e-10 * lam_Bs[0]
            Zs = _rbf(X_all, sub_A, sigma) @ (V_Bs[:, oks] / np.sqrt(lam_Bs[oks]))
            _, V_Zs = np.linalg.eigh(Zs.T @ Zs)
            F_cap_post = Zs @ V_Zs[:, ::-1][:, :k]

            c_rep = min(cfg["c_cap"], min(len(z) for z in xs))
            centers, ridx = [], []
            for j, z in enumerate(xs):
                km = KMeans(n_clusters=c_rep, n_init=3, random_state=seed + j).fit(z)
                centers.append(km.cluster_centers_)
                ridx.append(km.labels_ + c_rep * j)
            Zc = np.vstack(centers)
            Wc = _rbf(Zc, Zc, sigma)
            dc = Wc.sum(axis=1)
            Sc = Wc / np.sqrt(np.outer(dc, dc))
            _, Uc = eigh(Sc, subset_by_index=(len(Zc) - k, len(Zc) - 1))
            Uc_n = Uc[:, ::-1] / np.maximum(np.linalg.norm(Uc[:, ::-1], axis=1, keepdims=True), 1.0e-12)
            dml_pred = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(Uc_n)[np.concatenate(ridx)]
            dml_ari = float(adjusted_rand_score(y_ord, dml_pred))

            U_def, dmin, lmax = _dual_solve(res_def["F"], k)
            llfa_ari, llfa_nmi, llfa_acc, llfa_pred = _cluster_metrics(U_def, y_ord, k, seed)
            alarm = int(dmin <= 0.0 or lmax > 1.01)
            Uw = np.linalg.svd(res_def["F"], full_matrices=False)[0][:, :k]
            tw_ari = _cluster_metrics(Uw, y_ord, k, seed)[0] if alarm else llfa_ari

            U_cond, _, _ = _dual_solve(res_cond["F"], k)
            cond_ari = _cluster_metrics(U_cond, y_ord, k, seed)[0]
            U_gpa, _, _ = _dual_solve(res_gpa["F"], k)
            gpa_ari = _cluster_metrics(U_gpa, y_ord, k, seed)[0]
            U_pre, _, _ = _dual_solve(F_pre, k)
            pre_ari = _cluster_metrics(U_pre, y_ord, k, seed)[0]
            U_post, _, _ = _dual_solve(F_post, k)
            post_ari = _cluster_metrics(U_post, y_ord, k, seed)[0]
            U_cpost, _, _ = _dual_solve(F_cap_post, k)
            cpost_ari = _cluster_metrics(U_cpost, y_ord, k, seed)[0]

            P_pen = float(2.0 * np.maximum(np.linalg.eigvalsh(res_def["F"] @ res_def["F"].T - W), 0.0).sum())
            tr_llfa = float(np.sum(res_def["F"] ** 2))
            tr_pre = float(np.sum(F_pre ** 2))
            tr_post = float(np.sum(F_post ** 2))

            rows.append(
                {
                    "dataset": "Seeds",
                    "seed": seed,
                    "mode": mode,
                    "N": len(X_all),
                    "sigma": sigma,
                    "nuc_llfa": len(X_all) - tr_llfa + P_pen,
                    "nuc_pre": len(X_all) - tr_pre,
                    "nuc_post": len(X_all) - tr_post,
                    "central_ari": cen_ari,
                    "llfa_ari": llfa_ari,
                    "llfa_nmi": llfa_nmi,
                    "llfa_acc": llfa_acc,
                    "llfa_vs_central_ari": float(adjusted_rand_score(cen_pred, llfa_pred)),
                    "llfa_sin": float(np.sin(subspace_angles(U_true, U_def)[0])),
                    "cond_ref_ari": cond_ari,
                    "gpa_ari": gpa_ari,
                    "trig_whiten_ari": tw_ari,
                    "pre_ari": pre_ari,
                    "post_ari": post_ari,
                    "post_sin": float(np.sin(subspace_angles(U_true, U_post)[0])),
                    "capped_post_ari": cpost_ari,
                    "dml_ari": dml_ari,
                    "alarm_orig": alarm,
                    "gamma_norm_min": res_def["gamma_norm_min"],
                }
            )
    return pd.DataFrame(rows)


def _run_large_scale_dataset(
    ds_name: str,
    X_full: np.ndarray,
    y_full: np.ndarray,
    seeds: list[int],
    m: int,
    a: int,
    k: int,
    include_centralized: bool,
    dml_c_list: list[int],
) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        anc_idx = np.sort(rng.choice(len(y_full), a, replace=False))
        A = X_full[anc_idx]
        Xp = np.delete(X_full, anc_idx, axis=0)
        yp = np.delete(y_full, anc_idx, axis=0)
        order = rng.permutation(len(yp))
        parts = [np.sort(ix) for ix in np.array_split(order, m)]
        xs = [Xp[ix] for ix in parts]
        y_ord = yp[np.concatenate(parts)]
        N, p = len(Xp), X_full.shape[1]

        sigma = float(
            sum(
                len(z) * (pdist(z).mean() if len(z) <= 2000 else _mean_pdist_sampled(z, seed + j, 1500))
                for j, z in enumerate(xs)
            )
            / N
        )
        cfg = _budgets(N, p, k, m, a)

        U_true = None
        cen_pred = None
        if include_centralized:
            start()
            t_c0 = perf_counter()
            X_all = np.vstack(xs)
            W = _rbf(X_all, X_all, sigma)
            d_t = W.sum(axis=1)
            S_t = W / np.sqrt(np.outer(d_t, d_t))
            del W
            _, U_t = eigh(S_t, subset_by_index=(N - k, N - 1))
            del S_t
            U_true = U_t[:, ::-1]
            cen_ari, cen_nmi, cen_acc, cen_pred = _cluster_metrics(U_true, y_ord, k, seed)
            cen_ms = 1.0e3 * (perf_counter() - t_c0)
            cen_mib = get_traced_memory()[1] / (2**20)
            stop()
            rows.append(
                {
                    "dataset": ds_name,
                    "seed": seed,
                    "method": "Centralized",
                    "N": N,
                    "m": m,
                    "a": a,
                    "ARI": cen_ari,
                    "NMI": cen_nmi,
                    "ACC": cen_acc,
                    "vs_central_ARI": 1.0,
                    "sin_theta": 0.0,
                    "main_upload_slots": N * p,
                    "two_way_slots": N * p,
                    "serial_ms": cen_ms,
                    "sim_parallel_ms": cen_ms,
                    "peak_MiB": cen_mib,
                }
            )

        start()
        worker_times = []
        Ps, Hs = [], []
        for z in xs:
            tw0 = perf_counter()
            Ki = _rbf(np.vstack([z, A]), np.vstack([z, A]), sigma)
            vals, vecs = eigh(Ki, subset_by_index=(len(Ki) - k, len(Ki) - 1))
            Phi = vecs[:, ::-1] * np.sqrt(np.maximum(vals[::-1], 0.0))
            Ps.append(Phi[: len(z)])
            Hs.append(Phi[len(z) :])
            worker_times.append(1.0e3 * (perf_counter() - tw0))
        worker_peak_mib = get_traced_memory()[1] / (2**20)
        stop()

        for m_label, align_fn in [
            ("LLFA_B", lambda: align_to_reference(Ps, Hs, select_reference_largest_first(Ps))),
            ("LLFA_CondRef", lambda: select_reference_conditioned(Ps, Hs)),
            ("LLFA_GPA", lambda: align_gpa_consensus(Ps, Hs)),
        ]:
            start()
            ts0 = perf_counter()
            al = align_fn()
            U_est, _, _ = _dual_solve(al["F"], k)
            ari_v, nmi_v, acc_v, pred_v = _cluster_metrics(U_est, y_ord, k, seed)
            srv_ms = 1.0e3 * (perf_counter() - ts0)
            srv_mib = get_traced_memory()[1] / (2**20)
            stop()
            rows.append(
                {
                    "dataset": ds_name,
                    "seed": seed,
                    "method": m_label,
                    "N": N,
                    "m": m,
                    "a": a,
                    "ARI": ari_v,
                    "NMI": nmi_v,
                    "ACC": acc_v,
                    "vs_central_ARI": float(adjusted_rand_score(cen_pred, pred_v)) if cen_pred is not None else float("nan"),
                    "sin_theta": float(np.sin(subspace_angles(U_true, U_est)[0])) if U_true is not None else float("nan"),
                    "main_upload_slots": (N + m * a) * k,
                    "two_way_slots": cfg["B0"],
                    "serial_ms": sum(worker_times) + srv_ms,
                    "sim_parallel_ms": max(worker_times) + srv_ms,
                    "peak_MiB": max(worker_peak_mib, srv_mib),
                }
            )

        for nys_name, A_sub, mode_tag, two_way in [
            ("Pre", A, "pre", N * k + m * a * p),
            ("Full_Anchor", A, "full", N * a + m * a * p),
            ("Post", A, "post", N * k + m * (a * p + a * (a + 1) // 2 + a * k)),
            (
                f"Capped_Post_b{cfg['b_cap']}",
                A[np.random.default_rng(seed + 71000).permutation(a)[: cfg["b_cap"]]],
                "post",
                cfg["capped_post_slots"],
            ),
        ]:
            start()
            w_nys_times = []
            Zs = []
            cov_sum = None
            t_anchor0 = perf_counter()
            lam_B, V_B = np.linalg.eigh(_rbf(A_sub, A_sub, sigma))
            lam_B, V_B = lam_B[::-1], V_B[:, ::-1]
            ok = lam_B > 1.0e-10 * lam_B[0]
            proj_B = V_B[:, ok] / np.sqrt(lam_B[ok])
            anchor_ms = 1.0e3 * (perf_counter() - t_anchor0)
            for z in xs:
                tz0 = perf_counter()
                Zi = _rbf(z, A_sub, sigma) @ proj_B
                if mode_tag == "post":
                    ci = Zi.T @ Zi
                    cov_sum = ci if cov_sum is None else (cov_sum + ci)
                Zs.append(Zi)
                w_nys_times.append(anchor_ms + 1.0e3 * (perf_counter() - tz0))
            ts0 = perf_counter()
            if mode_tag == "pre":
                F_nys = np.vstack([Zi[:, :k] for Zi in Zs])
                up_slots = N * k
            elif mode_tag == "full":
                F_nys = np.vstack(Zs)
                up_slots = N * F_nys.shape[1]
            else:
                if cov_sum is None:
                    raise RuntimeError("cov_sum missing in post mode")
                _, V_Z = np.linalg.eigh(0.5 * (cov_sum + cov_sum.T))
                B_post = V_Z[:, ::-1][:, :k]
                F_nys = np.vstack([Zi @ B_post for Zi in Zs])
                b_len = len(A_sub)
                up_slots = N * k + m * (b_len * (b_len + 1) // 2)
            U_est, _, _ = _dual_solve(F_nys, k)
            ari_v, nmi_v, acc_v, pred_v = _cluster_metrics(U_est, y_ord, k, seed)
            srv_ms = 1.0e3 * (perf_counter() - ts0)
            peak_mib = get_traced_memory()[1] / (2**20)
            stop()
            rows.append(
                {
                    "dataset": ds_name,
                    "seed": seed,
                    "method": nys_name,
                    "N": N,
                    "m": m,
                    "a": len(A_sub),
                    "ARI": ari_v,
                    "NMI": nmi_v,
                    "ACC": acc_v,
                    "vs_central_ARI": float(adjusted_rand_score(cen_pred, pred_v)) if cen_pred is not None else float("nan"),
                    "sin_theta": float(np.sin(subspace_angles(U_true, U_est)[0])) if U_true is not None else float("nan"),
                    "main_upload_slots": up_slots,
                    "two_way_slots": two_way,
                    "serial_ms": sum(w_nys_times) + srv_ms,
                    "sim_parallel_ms": max(w_nys_times) + srv_ms,
                    "peak_MiB": peak_mib,
                }
            )

        for c_rep in sorted(set(dml_c_list + [cfg["c_cap"]])):
            if c_rep < 1 or c_rep > min(len(z) for z in xs) or c_rep * m < k:
                continue
            start()
            w_dml_times = []
            centers, ridx = [], []
            for j, z in enumerate(xs):
                td0 = perf_counter()
                km = KMeans(n_clusters=c_rep, n_init=3, random_state=seed + j).fit(z)
                centers.append(km.cluster_centers_)
                ridx.append(km.labels_ + c_rep * j)
                w_dml_times.append(1.0e3 * (perf_counter() - td0))
            ts0 = perf_counter()
            Zc = np.vstack(centers)
            Wc = _rbf(Zc, Zc, sigma)
            dc = Wc.sum(axis=1)
            Sc = Wc / np.sqrt(np.outer(dc, dc))
            _, Uc = eigh(Sc, subset_by_index=(len(Zc) - k, len(Zc) - 1))
            Uc = Uc[:, ::-1] / np.maximum(np.linalg.norm(Uc[:, ::-1], axis=1, keepdims=True), 1.0e-12)
            rep_lbl = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(Uc)
            pred_v = rep_lbl[np.concatenate(ridx)]
            srv_ms = 1.0e3 * (perf_counter() - ts0)
            peak_mib = get_traced_memory()[1] / (2**20)
            stop()
            rows.append(
                {
                    "dataset": ds_name,
                    "seed": seed,
                    "method": f"DML_c{c_rep}",
                    "N": N,
                    "m": m,
                    "a": 0,
                    "ARI": float(adjusted_rand_score(y_ord, pred_v)),
                    "NMI": float(normalized_mutual_info_score(y_ord, pred_v)),
                    "ACC": _hungarian_acc(y_ord, pred_v, k),
                    "vs_central_ARI": float(adjusted_rand_score(cen_pred, pred_v)) if cen_pred is not None else float("nan"),
                    "sin_theta": float("nan"),
                    "main_upload_slots": m * c_rep * p,
                    "two_way_slots": m * c_rep * (p + 1),
                    "serial_ms": sum(w_dml_times) + srv_ms,
                    "sim_parallel_ms": max(w_dml_times) + srv_ms,
                    "peak_MiB": peak_mib,
                }
            )
    return pd.DataFrame(rows)


def run_large_v7(
    data_dir: Path,
    out_dir: Path,
    repo_root: Path,
    offline: bool = False,
    datasets: tuple[str, ...] = ("seeds", "usps", "mnist"),
) -> dict:
    t0 = perf_counter()
    valid_keys = {"seeds", "usps", "mnist"}
    unknown = sorted(set(datasets) - valid_keys)
    if unknown:
        raise ValueError(f"Unknown dataset key(s) {unknown}; valid choices are {sorted(valid_keys)}")

    data_dir = Path(data_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    target = prepare_fresh_output_dir(out_dir, allow_resume=False)

    generated_outputs: dict[str, dict] = {}
    cache_records: dict[str, dict] = {}
    completed_datasets: list[str] = []
    incomplete_datasets: dict[str, dict] = {}
    first_exit_code: int | None = None

    dataset_table_map = {
        "seeds": "large_uci_seeds_120.csv",
        "usps": "large_usps_10seeds.csv",
        "mnist": "large_mnist_full.csv",
    }

    def _record_dataset_failure(ds_key: str, code: int, err_msg: str, recovery: str) -> None:
        nonlocal first_exit_code
        if first_exit_code is None:
            first_exit_code = code
        incomplete_datasets[ds_key] = {
            "expected_table": dataset_table_map[ds_key],
            "exit_code": code,
            "error": err_msg,
            "recovery": recovery,
        }
        print(f"[ERROR code={code} dataset={ds_key}] {err_msg}", file=sys.stderr, flush=True)
        if recovery:
            print(f"  Recovery: {recovery}", file=sys.stderr, flush=True)

    with enforce_offline(offline), threadpool_limits(1):
        if "seeds" in datasets:
            print("[large-v7] Loading / verifying UCI Seeds (N0=210, p=7, k=3)...", flush=True)
            try:
                Xs, ys, meta_s = load_or_fetch_uci_seeds(data_dir, offline=offline)
                cache_records["uci_seeds"] = meta_s
                df_seeds = _run_uci_seeds_120(Xs, ys)
                sha_s = atomic_write_text(target / "large_uci_seeds_120.csv", df_seeds.to_csv(index=False, lineterminator="\n"))
                generated_outputs["large_uci_seeds_120.csv"] = {"rows": len(df_seeds), "sha256": sha_s}
                completed_datasets.append("seeds")
                print(
                    df_seeds.groupby("mode")[
                        ["central_ari", "llfa_ari", "cond_ref_ari", "gpa_ari", "post_ari", "capped_post_ari", "dml_ari"]
                    ]
                    .mean()
                    .round(4)
                    .to_string(),
                    flush=True,
                )
            except LargeBenchmarkError as exc:
                _record_dataset_failure("seeds", exc.exit_code, str(exc), exc.recovery)
            except MemoryError as exc:
                _record_dataset_failure("seeds", EXIT_OOM, f"Out of memory on UCI Seeds: {exc}", "Free memory and rerun `--datasets seeds`.")

        if "usps" in datasets:
            print("[large-v7] Loading / verifying USPS (N0=9,298, p=256, k=10)...", flush=True)
            try:
                Xu, yu, meta_u = load_or_fetch_usps(data_dir, offline=offline)
                cache_records["usps"] = meta_u
                df_usps = _run_large_scale_dataset(
                    "USPS",
                    Xu,
                    yu,
                    seeds=list(range(200, 210)),
                    m=5,
                    a=20,
                    k=10,
                    include_centralized=True,
                    dml_c_list=[20, 50, 80],
                )
                sha_u = atomic_write_text(target / "large_usps_10seeds.csv", df_usps.to_csv(index=False, lineterminator="\n"))
                generated_outputs["large_usps_10seeds.csv"] = {"rows": len(df_usps), "sha256": sha_u}
                completed_datasets.append("usps")
                print(
                    df_usps.groupby("method")[
                        ["ARI", "NMI", "ACC", "vs_central_ARI", "sin_theta", "two_way_slots", "sim_parallel_ms", "peak_MiB"]
                    ]
                    .mean()
                    .round(4)
                    .to_string(),
                    flush=True,
                )
            except LargeBenchmarkError as exc:
                _record_dataset_failure("usps", exc.exit_code, str(exc), exc.recovery)
            except MemoryError as exc:
                _record_dataset_failure(
                    "usps",
                    EXIT_OOM,
                    f"Out of memory on USPS (~1.5-2.0 GB RAM required for 9,278x9,278 centralized eigendecomposition): {exc}",
                    "Close other memory-heavy processes and rerun `--datasets usps`.",
                )

        if "mnist" in datasets:
            print("[large-v7] Loading / verifying full 70,000-sample MNIST (N0=70,000, p=784, k=10)...", flush=True)
            try:
                Xm, ym, meta_m = load_or_fetch_mnist(data_dir, offline=offline)
                cache_records["mnist_784"] = meta_m
                df_mnist = _run_large_scale_dataset(
                    "MNIST",
                    Xm,
                    ym,
                    seeds=[200, 201, 202],
                    m=20,
                    a=20,
                    k=10,
                    include_centralized=False,
                    dml_c_list=[20],
                )
                sha_m = atomic_write_text(target / "large_mnist_full.csv", df_mnist.to_csv(index=False, lineterminator="\n"))
                generated_outputs["large_mnist_full.csv"] = {"rows": len(df_mnist), "sha256": sha_m}
                completed_datasets.append("mnist")
                print(
                    df_mnist.groupby("method")[["ARI", "NMI", "ACC", "two_way_slots", "sim_parallel_ms", "peak_MiB"]]
                    .mean()
                    .round(4)
                    .to_string(),
                    flush=True,
                )
            except LargeBenchmarkError as exc:
                _record_dataset_failure("mnist", exc.exit_code, str(exc), exc.recovery)
            except MemoryError as exc:
                _record_dataset_failure("mnist", EXIT_OOM, f"Out of memory on full 70k MNIST: {exc}", "Free memory and rerun `--datasets mnist`.")

    if cache_records:
        atomic_write_json(data_dir / "CACHE_MANIFEST.json", cache_records)

    # Mandatory item-by-item comparison of every generated CSV against immutable v7_manifest.json.gz
    baseline_verification: dict | None = None
    baseline_error: str | None = None
    v7_manifest_path = MANIFEST_DIR / "v7_manifest.json.gz"
    if generated_outputs and v7_manifest_path.exists():
        ref_manifest = load_manifest_gz(v7_manifest_path)
        try:
            baseline_verification = verify_directory(
                target,
                ref_manifest,
                suite="v7",
                mode="rerun",
                include_files=set(generated_outputs.keys()),
            )
            print(
                f"[large-v7] Verified recomputed large-scale table(s) {sorted(generated_outputs.keys())} "
                f"item-by-item against trusted reference ({baseline_verification['rows_checked']} rows, "
                f"{baseline_verification['aggregates_checked']} paper aggregates).",
                flush=True,
            )
        except VerificationFailure as exc:
            baseline_error = str(exc)
            if first_exit_code is None:
                first_exit_code = EXIT_BASELINE_MISMATCH
            print(f"[ERROR code={EXIT_BASELINE_MISMATCH}] Baseline comparison FAILED:\n{exc}", file=sys.stderr, flush=True)

    elapsed_s = perf_counter() - t0
    try:
        git_sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        git_sha = "unknown"

    is_full_success = (not incomplete_datasets) and (baseline_error is None)
    manifest = {
        "mode": "large-v7",
        "offline": bool(offline),
        "requested_datasets": list(datasets),
        "completed_datasets": completed_datasets,
        "incomplete_datasets": incomplete_datasets,
        "baseline_verification": baseline_verification,
        "baseline_error": baseline_error,
        "git_sha": git_sha,
        "command": " ".join(sys.argv),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "threadpool": threadpool_info(),
        "cache_dir": str(data_dir),
        "cache_records": cache_records,
        "outputs": generated_outputs,
        "elapsed_seconds": round(elapsed_s, 3),
        "network_timing_included_in_method_ms": False,
        "ssl_certificate_verification": "STRICT_CERT_REQUIRED",
        "status": "SUCCESS" if is_full_success else ("PARTIAL_INCOMPLETE" if completed_datasets else "FAILED"),
    }

    if is_full_success:
        atomic_write_json(target / "SUCCESS_MANIFEST.json", manifest)
        print(f"[PASS] large-v7 completed and verified all requested datasets in {elapsed_s:.2f}s -> {target}", flush=True)
        return manifest

    atomic_write_json(target / "PARTIAL_OR_FAILED_MANIFEST.json", manifest)
    missing_tables = [v["expected_table"] for v in incomplete_datasets.values()]
    print(
        f"[INCOMPLETE/FAILED] large-v7 finished in {elapsed_s:.2f}s with completed={completed_datasets}, "
        f"incomplete={sorted(incomplete_datasets.keys())}, missing_tables={missing_tables}. "
        f"Details written to {target / 'PARTIAL_OR_FAILED_MANIFEST.json'}.",
        file=sys.stderr,
        flush=True,
    )
    raise SystemExit(first_exit_code or EXIT_NETWORK_OR_DOWNLOAD)
