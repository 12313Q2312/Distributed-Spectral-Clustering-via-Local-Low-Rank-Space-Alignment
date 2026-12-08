"""Full MNIST benchmark: python -m experiments.stage9_mnist_colab [--smoke-test] [--seeds 0 1 2]."""
import argparse
import csv
import os
from pathlib import Path
import platform
import statistics
import tempfile
import time
import tracemalloc

import numpy as np
import scipy
import sklearn
from sklearn.datasets import fetch_openml, get_data_home
from threadpoolctl import threadpool_limits

from src.baselines import dml_sc, nystrom_sc
from src.data import DistributedData
from src.kernels import estimate_global_sigma
from src.metrics import clustering_scores
from src.proposed import local_factorize, procrustes_align, server_sc_dual, summarize_gamma_health

OUT = Path(__file__).resolve().parents[1] / "results" / "stage9_mnist_colab"
K, R, A = 10, 10, 20
FULL_N, FEATURES = 70_000, 784
METRICS = ("ACC", "ARI", "NMI", "upload", "upload_pct", "download",
           "parallel_s", "server_ms", "peak_MB", "axis_ratio", "plane_ratio", "lambda_max")


def log(message):
    print(message, flush=True)


def load_mnist(smoke):
    # OpenML mnist_784 v1 is the standard 70,000-sample Yann LeCun MNIST concatenation
    # [train (60,000); test (10,000)]. Cache both raw archive and 2,000-sample smoke subset
    # under gitignored data_cache/ so local smoke runs complete in seconds without pandas.
    cache_root = Path(__file__).resolve().parents[1] / "data_cache"
    data_home = cache_root / "openml_raw"
    data_home.mkdir(parents=True, exist_ok=True)
    cache = data_home / "stage9_openml554_v1_smoke2000_seed0.npz"
    npz_archive = cache_root / "mnist.npz"
    if smoke and cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            pixels, labels = saved["pixels"], saved["labels"]
    else:
        if npz_archive.exists():
            log(f"Loading cached MNIST archive {npz_archive}")
            with np.load(npz_archive, allow_pickle=False) as arch:
                x_tr, y_tr = arch["x_train"], arch["y_train"]
                x_te, y_te = arch["x_test"], arch["y_test"]
            pixels = np.vstack([x_tr.reshape(len(x_tr), FEATURES), x_te.reshape(len(x_te), FEATURES)])
            labels = np.concatenate([y_tr, y_te]).astype(np.int64)
        else:
            log("Loading OpenML mnist_784 v1 (first download/ARFF parse can take several minutes)")
            try:
                data = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto", data_home=str(data_home))
            except ImportError:
                data = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff", data_home=str(data_home))
            if data.data.shape != (FULL_N, FEATURES):
                raise ValueError(f"Unexpected MNIST shape: {data.data.shape}")
            pixels, labels = data.data, np.asarray(data.target, dtype=np.int64)
        if smoke:
            idx = np.sort(np.random.default_rng(0).choice(FULL_N, 2000, replace=False))
            pixels, labels = pixels[idx], labels[idx]
            with tempfile.NamedTemporaryFile(dir=cache.parent, suffix=".npz", delete=False) as tmp:
                temp_path = Path(tmp.name)
            try:
                np.savez(temp_path, pixels=pixels.astype(np.uint8), labels=labels)
                temp_path.replace(cache)
            finally:
                temp_path.unlink(missing_ok=True)
    n = 2000 if smoke else FULL_N
    if pixels.shape != (n, FEATURES) or labels.shape != (n,) or not np.isin(labels, range(K)).all():
        raise ValueError("Invalid MNIST features or labels")
    return pixels.astype(np.float64) / 255.0, labels


def prepare(X, y, m, seed):
    rng = np.random.default_rng(seed)
    anchors = np.sort(rng.choice(len(X), A, replace=False))
    private = np.setdiff1d(np.arange(len(X)), anchors, assume_unique=True)
    # Same balanced random split as Stage 6 for these exactly divisible sizes.
    shards = [np.sort(ix) for ix in np.array_split(rng.permutation(private), m)]
    if not np.array_equal(np.sort(np.concatenate([anchors, *shards])), np.arange(len(X))):
        raise ValueError("Invalid anchor/private partition")
    data = DistributedData([X[ix] for ix in shards], [y[ix] for ix in shards], shards, "balanced")
    sigma, _ = estimate_global_sigma(data.X_list, sigma_scale=1., weighted=True,
                                     max_samples=2000, rng=np.random.default_rng(10000 + seed))
    return data, X[anchors], sigma


def hardware():
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    cores = os.cpu_count()
    usable = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else cores
    if hasattr(os, "sysconf"):
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    elif os.name == "nt":
        import ctypes

        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        memory = stat.ullTotalPhys / 1e9
    else:
        memory = float("nan")
    return (f"CPU: {cpu}; logical CPUs: {cores} ({usable} available); "
            f"system RAM: {memory:.2f} GB; Python {platform.python_version()}, "
            f"NumPy {np.__version__}, SciPy {scipy.__version__}, scikit-learn {sklearn.__version__}; "
            "BLAS/OpenMP threads: 1.")


def run_seed(X, y, m, seed, smoke):
    log(f"seed={seed}: splitting samples and estimating bandwidth")
    data, anchors, sigma = prepare(X, y, m, seed)
    n = sum(map(len, data.X_list))
    raw = n * FEATURES
    labels = data.y_global_order
    meta = dict(mode="smoke" if smoke else "full", seed=seed, N0=len(X), N=n,
                d=FEATURES, k=K, m=m, r=R, a=A, sigma=sigma)
    status = "skipped (smoke protocol)" if smoke else "OOM (>39.2 GB dense float64 kernel)"
    rows = [dict(**meta, method="Centralized", status=status, upload=raw, upload_pct=100., download=0)]
    log(f"seed={seed} Centralized: {status}; no allocation")

    def record(name, prediction, up, down, worker_s, server_s, peak, **diagnostics):
        scores = clustering_scores(labels, prediction)
        rows.append(dict(**meta, method=name, status="ok", **scores, upload=up, upload_pct=100*up/raw,
                         download=down, parallel_s=worker_s+server_s, server_ms=1000*server_s,
                         peak_MB=peak/1e6, **diagnostics))
        log(f"seed={seed} {name}: ARI={scores['ARI']:.5f}, simulated={worker_s+server_s:.3f}s, "
            f"server={1000*server_s:.1f}ms, traced peak={peak/1e6:.2f}MB")

    private, shared, times = [], [], []
    tracemalloc.start()
    try:
        for i, shard in enumerate(data.X_list):
            t = time.perf_counter()
            # This Stage 7 solver passes v0=np.ones(t_i) to eigsh. Exercise it in both modes.
            p, h, eigenvalues = local_factorize(shard, anchors, sigma, R, dense_threshold=0)
            times.append(time.perf_counter()-t)
            del eigenvalues
            private.append(p)
            shared.append(h)
            log(f"seed={seed} shared LLSA factors {i+1}/{m}: {times[-1]:.3f}s")
        shared_peak = tracemalloc.get_traced_memory()[1]
        for align in (True, False):
            name = "LLSA (Variant B, r=10)" if align else "LLSA (NoAlign, r=10)"
            log(f"seed={seed} starting {name}")
            tracemalloc.reset_peak()
            start = time.perf_counter()
            diagnostics = {}
            if align:
                alignment = procrustes_align(private, shared, int(np.argmax(data.sizes)))
                factor = np.vstack(alignment[0])
                health = summarize_gamma_health(alignment[3])
                diagnostics = dict(axis_ratio=health["sign_ratio_min"], plane_ratio=health["rot_ratio_min"])
                del alignment
            else:
                factor = np.vstack(private)
            result = server_sc_dual(factor, K, seed=seed, n_init=20)
            server_s = time.perf_counter()-start
            peak = max(shared_peak, tracemalloc.get_traced_memory()[1])
            record(name, result["labels"], (n+m*A)*R, 0, max(times), server_s, peak,
                   lambda_max=result["lam_max"], **diagnostics)
            del factor, result
    finally:
        tracemalloc.stop()
    del private, shared, p, h
    for name, rank in (("Nystrom (same rank, r=10)", R), ("Nystrom (full anchor, a=20)", A),
                       ("DML (c=20/node)", None)):
        log(f"seed={seed} starting {name}")
        tracemalloc.start()
        try:
            if rank is None:
                result = dml_sc(data, K, sigma, n_codewords=20, seed=seed)
                down = result["n_codewords_total"]
                up = down * FEATURES
            else:
                result = nystrom_sc(data, K, sigma, anchors, rank=rank, seed=seed)
                up = n * result["rank_used"]
                down = m * A * result["rank_used"]
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        cost = result["cost"]
        if cost.comm_floats != up + down:
            raise ValueError(f"Communication mismatch: {name}")
        record(name, result["labels"], up, down, cost.max_worker_time, cost.server_time, peak)
        del result
    return rows


def write_results(folder, rows, environment):
    folder.mkdir(parents=True, exist_ok=True)
    fields = [*rows[0].keys(), *(key for key in METRICS if key not in rows[0])]
    first = rows[0]
    lines = ["# MNIST distributed spectral clustering", "", environment, "",
             f"Mode: {first['mode']}; N0={first['N0']}, N={first['N']}, d=784, k=r=10, a=20, "
             f"m={first['m']}, s=1; completed seeds: {sorted({row['seed'] for row in rows})}.", "",
             "Mean ± sample SD; a single seed has no SD. Communication counts are main-stage "
             "scalars (public anchors preinstalled); upload % uses N × 784. Parallel time is "
             "slowest worker + server. Peak MB is tracemalloc peak for the method in the serial "
             "simulator, excluding input preparation and scoring. Both LLSA branches include "
             "the shared factorization peak and worker times. Axis/plane are the minimum anchor "
             "singular-value ratios across nonreference nodes.", "",
             "Centralized is a protocol exclusion, not a measured OOM. In full mode the private "
             "dense kernel alone takes 39.178 GB (39.2 GB rounded); additional arrays increase "
             "the requirement. DML uses 20 representatives/node, 3 local initializations; all "
             "five methods use 20 initializations for their final 10-way clustering.", "",
             "| Method | Status | ACC | ARI | NMI | Up | Up % | Down | Parallel s | Server ms | "
             "Peak MB | Axis ratio | Plane ratio | λmax(G) |", "|"+"---|"*14]
    for method in dict.fromkeys(row["method"] for row in rows):
        group = [row for row in rows if row["method"] == method]
        cells = [method, group[0]["status"]]
        for key in METRICS:
            values = [row[key] for row in group if key in row]
            digits = 0 if key in ("upload", "download") else 6
            cell = "—"
            if values:
                cell = f"{statistics.mean(values):.{digits}f}"
                if len(values) > 1:
                    cell += f" ± {statistics.stdev(values):.{digits}f}"
            cells.append(cell)
        lines.append("| "+" | ".join(cells)+" |")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp)
        with (path/"per_seed.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        (path/"summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
        for filename in ("per_seed.csv", "summary.md"):
            (path/filename).replace(folder/filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    seeds = args.seeds or ([0] if args.smoke_test else [0, 1, 2])
    if len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2**32-20 for seed in seeds):
        parser.error("Provide distinct nonnegative seeds below 2**32-20.")
    if args.smoke_test and len(seeds) != 1:
        parser.error("--smoke-test accepts exactly one seed")
    folder = OUT/"smoke" if args.smoke_test else OUT
    environment = hardware()
    log(environment)
    X, y = load_mnist(args.smoke_test)
    rows = []
    with threadpool_limits(limits=1):
        for seed in seeds:
            start = time.perf_counter()
            rows.extend(run_seed(X, y, 5 if args.smoke_test else 20, seed, args.smoke_test))
            write_results(folder, rows, environment)
            log(f"seed={seed} finished in {time.perf_counter()-start:.2f}s; results: {folder}")


if __name__ == "__main__":
    main()
