# Distributed Spectral Clustering by Aligning Low-Rank Factors of Local Kernel Matrices

[![CI](https://github.com/12313Q2312/Distributed-Spectral-Clustering-via-Local-Low-Rank-Space-Alignment/actions/workflows/ci.yml/badge.svg)](https://github.com/12313Q2312/Distributed-Spectral-Clustering-via-Local-Low-Rank-Space-Alignment/actions/workflows/ci.yml)
[![Python 3.12 Verified](https://img.shields.io/badge/Python-3.12%20(verified)-3776AB?logo=python&logoColor=white)](requirements-v7.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official reproducible code, mathematical verification, and benchmark evidence for **Local Low-Rank Factor Alignment (LLFA)** (named **LLSA** in historical repository paths and commits).

- **Communication & privacy scope**: After shared setup (feature standardization or bandwidth aggregation and anchor distribution), each worker uploads one rank-$r$ augmented kernel factor of size $(n_i + a)r$ scalars (total main-stage factor upload $(N + ma)r$). End-to-end execution involves multiple lightweight exchanges when counting setup and final label delivery. Keeping raw rows local provides **no formal privacy guarantee**, as transmitted moments and factor blocks carry sample information.
- **Branch & version map**:
  - **Current V7 manuscript branch**: `revision/llfa-v7-repro` (until the pull request is merged into `main`, clone with `-b revision/llfa-v7-repro` as shown below).
  - **Frozen V6 evidence commit**: [`1051565570fcae8afdb9b2bf5575a115d0d1b5f8`](https://github.com/12313Q2312/Distributed-Spectral-Clustering-via-Local-Low-Rank-Space-Alignment/tree/1051565570fcae8afdb9b2bf5575a115d0d1b5f8) (`revision/llfa-v6-evidence`).
  - **Historical LLSA release**: [`1e375bb73d3108608b355ebdea107acfc2765998`](https://github.com/12313Q2312/Distributed-Spectral-Clustering-via-Local-Low-Rank-Space-Alignment/tree/1e375bb73d3108608b355ebdea107acfc2765998) (`main`).

---

## Quick Start: Current Paper (LLFA V7) Clean-Clone Reproduction

All commands below run from the repository source tree in a clean **Python 3.12** environment with single-threaded BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `BLIS_NUM_THREADS=1`). Output directories must not already exist (overwrite is refused by default so committed archives are never silently modified).

### Linux / macOS (`bash`)

```bash
set -euo pipefail
git clone -b revision/llfa-v7-repro https://github.com/12313Q2312/Distributed-Spectral-Clustering-via-Local-Low-Rank-Space-Alignment.git LLFA-V7
cd LLFA-V7

# Option A: One-command fail-fast isolated setup + verification (auto-detects Python 3.12 or 3.10..3.14; never modifies global Python)
bash scripts/setup_and_reproduce.sh check    # or: setup-only | paper | large | all

# Option B: Step-by-step explicit commands inside isolated .venv
bash scripts/setup_and_reproduce.sh setup-only
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1

# 1. Strict offline archive audit, unit tests, anti-leakage & fault-injection guards (~5s; NOT a benchmark rerun)
./.venv/bin/python reproduce.py --mode check-v7 --offline

# 2. Fast offline end-to-end smoke computation + diagnostic vector PDF (~5s)
./.venv/bin/python reproduce.py --mode smoke-v7 --offline --output ../llfa-smoke

# 3. Full offline recomputation of all built-in V7 paper tables from raw features + baseline audit (~4-15 min)
./.venv/bin/python reproduce.py --mode paper-v7 --offline --output ../llfa-paper

# 4. Rebuild V7 publication vector figures (fig1..fig4.pdf) & manifest strictly from ../llfa-paper (~5s)
./.venv/bin/python reproduce.py --mode figures-v7 --input ../llfa-paper --output ../llfa-figures

# 5. External & large-scale benchmarks (caches UCI Seeds, USPS, and full 70k MNIST with strict TLS & baseline audit)
./.venv/bin/python reproduce.py --mode large-v7 --data-dir ../llfa-data --output ../llfa-large
```

### Windows (`PowerShell`)

```powershell
$ErrorActionPreference = "Stop"
git clone -b revision/llfa-v7-repro https://github.com/12313Q2312/Distributed-Spectral-Clustering-via-Local-Low-Rank-Space-Alignment.git LLFA-V7
Set-Location .\LLFA-V7

# Option A: One-command fail-fast isolated setup + verification (auto-detects Python 3.12 / uv / 3.10..3.14; NEVER touches global Python)
powershell -ExecutionPolicy Bypass -File .\scripts\setup_and_reproduce.ps1 -Stage check   # or: setup-only | paper | large | all

# Option B: Step-by-step explicit commands using the isolated .venv interpreter directly
powershell -ExecutionPolicy Bypass -File .\scripts\setup_and_reproduce.ps1 -Stage setup-only
if (-not (Test-Path .\.venv\Scripts\python.exe)) { throw "Virtualenv missing; aborting to protect global Python." }
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:BLIS_NUM_THREADS = "1"

.\.venv\Scripts\python.exe reproduce.py --mode check-v7 --offline
.\.venv\Scripts\python.exe reproduce.py --mode smoke-v7 --offline --output ..\llfa-smoke
.\.venv\Scripts\python.exe reproduce.py --mode paper-v7 --offline --output ..\llfa-paper
.\.venv\Scripts\python.exe reproduce.py --mode figures-v7 --input ..\llfa-paper --output ..\llfa-figures
.\.venv\Scripts\python.exe reproduce.py --mode large-v7 --data-dir ..\llfa-data --output ..\llfa-large
```

---

## V7 Modes, Resource Requirements & Offline Policy

| Mode | Network Access | What It Actually Does | Estimated Time / Peak RAM / Disk |
| :--- | :---: | :--- | :--- |
| `check-v7 --offline` | **Forbidden** (socket-blocked) | Runs unit, anti-leakage & fault-injection tests (compatible with `python -O`) and verifies committed V6 & V7 CSV archives against immutable manifests (`experiments/llfa_v7/manifests/`). **Audit only — does not rerun benchmarks.** | ~5 s / < 250 MB / 0 B |
| `smoke-v7 --offline` | **Forbidden** | Computes a fresh 6-trial miniature benchmark (`Wine`, 3 seeds × 2 regimes) across LLFA, Conditioned-Ref, GPA Consensus, Pre, Post, DML, and Centralized, exporting CSVs + `smoke_diagnostic.pdf`. | ~5 s / < 250 MB / < 1 MB |
| `paper-v7 --offline` | **Forbidden** | Recomputes from raw built-in features and analytic formulas all 9 offline V7 CSV tables: `theory_examples.csv`, `dev_240_audit.csv`, `confirmatory_480.csv` (seeds `200..229`), `alt_shift_randproj_120.csv`, `paired_bootstrap_v7.csv` (50,000 resamples), `wdbc_bandwidth_interp.csv`, `iris_ref_kmeans_sensitivity.csv`, `anchor_and_rank_sweep.csv`, and `timing_and_ondemand_grid.csv`. | ~3–5 min / < 400 MB / ~2 MB |
| `figures-v7` | None | Reads **only** from `--input` (never falls back to another directory), validates point counts and aggregate values, and writes `fig1.pdf`–`fig4.pdf`, `paper_tables_v7.md`, and `results_manifest_offline.csv`. | ~5 s / < 250 MB / ~1 MB |
| `large-v7` | Online on first cache fill (strict TLS verification across multi-mirrors); `--offline` supported once cached | Runs unseen confirmatory benchmarks on external datasets cached atomically in `--data-dir`: **UCI Seeds** ($N_0=210$, 120 trials), **USPS** ($N_0=9{,}298$, 10 seeds with exact centralized target), and **full MNIST** ($N_0=70{,}000, m=20, a=20$, 3 seeds; never silently downsampled). Isolates per-dataset failures (`--datasets seeds,usps,mnist`), records incomplete items in `PARTIAL_OR_FAILED_MANIFEST.json`, and verifies every recomputed CSV cell-by-cell against `v7_manifest.json.gz` (exit codes: `21` download/offline miss, `22` corrupt cache, `23` OOM, `24` baseline mismatch). | ~3–6 min (excl. download) / ~1.5 GB (USPS centralized) & ~350 MB (MNIST distributed) / ~35 MB cache |

### Environment Support Matrix

- **Verified locked stack (`requirements-v7.txt`)**: CPython `3.12` (`3.12.15` / `3.12.16`) on Windows 11 x86-64 and Ubuntu Linux x86-64 with `numpy==2.3.5`, `scipy==1.17.0`, `scikit-learn==1.8.0`, `pandas==2.2.3`, `threadpoolctl==3.6.0`, `matplotlib==3.11.2`, and single-thread OpenBLAS `0.3.30`.
- **Installable compatibility range (`pyproject.toml`)**: Python `>=3.10,<3.15` with `numpy>=1.26,<3`, `scipy>=1.11,<2`, `scikit-learn>=1.4,<2`, `pandas>=2.2,<3`, `threadpoolctl>=3.1,<4`, `matplotlib>=3.8,<4`. Different BLAS libraries (e.g., MKL vs. OpenBLAS) can introduce $10^{-15}$–$10^{-11}$ floating-point ULP differences in matrix traces or arbitrary orientations inside tied eigenspaces; subspace checks therefore compare orthogonal projectors rather than raw eigenvector signs.
- **Source-tree execution**: `reproduce.py` and `experiments/` drivers locate committed manifests and historical baselines relative to the repository root and must be invoked from a Git checkout.

---

## Key Empirical & Methodological Clarifications

1. **Dual vs. Explicit vs. Centralized Memory and Runtime ($N = 10{,}000, m = 10, r = k = 3, a = 10$)**:
   In `results/stage5d_summary.csv` (random anchors), the three implementations record:
   - **Centralized spectral clustering**: `2,400.16 MB` tracked peak allocation / `2,333.2 ms` simulated time;
   - **Explicit $N \times N$ LLFA (Version A, unclipped)**: `1,604.75 MB` tracked peak allocation / `1,909.6 ms` simulated parallel time;
   - **Dual $r \times r$ LLFA (Version B)**: `24.73 MB` tracked peak allocation / `69.8 ms` simulated parallel time (matching Version A eigenvalues to `4.44e-16` and subspace projector to `1.68e-15`).
   Thus Dual Version B reduces tracked solver peak memory by **$97.1\times$ relative to Centralized** and **$64.9\times$ relative to Explicit Version A**, and reduces simulated parallel time by **$33.4\times$ relative to Centralized** and **$27.4\times$ relative to Explicit Version A**. Memory figures measure Python `tracemalloc` peak allocations inside the solver phase on a single host (excluding Python interpreter startup and OS resident pages); timings are single-host serial/simulated-parallel measurements without live network latency.
2. **Centralized Spectral Clustering Is a Graph Target, Not an External-Label Upper Bound**:
   Centralized normalized spectral clustering defines the exact leading $k$-dimensional eigenspace of $S = D^{-1/2} W D^{-1/2}$ that distributed methods seek to approximate, so principal angles $\sin\theta_{\max}$ and `ARI vs. centralized` measure fidelity to that spectral target. Because $S$ itself need not align optimally with external class labels (and can collapse under shifted local bandwidths, as on WDBC severe shift), centralized external ARI is **not** a theoretical upper bound on external clustering ARI.
3. **Scope of `Fed-R`**:
   `Fed-R` implements only the multi-round similarity-reconstruction objective of FedSC (Qiao et al., NeurIPS 2023, Eqs. 9–16) paired with the shared dense normalized readout B for controlled comparison; it omits FedSC's adaptive rank selection, $k$-NN sparsification, and privacy mechanisms, and must not be interpreted as a full-system benchmark of original FedSC.

---

## Repository Structure

```text
.
├── .github/workflows/
│   ├── ci.yml                                 # Push & PR CI on Ubuntu + Windows (Python 3.12, offline checks, fault injection)
│   └── large-benchmarks.yml                   # Manual workflow_dispatch runner for external datasets (Seeds, USPS, MNIST)
├── scripts/
│   ├── setup_and_reproduce.ps1                # Fail-fast Windows one-click venv setup & reproduction runner
│   └── setup_and_reproduce.sh                 # Fail-fast Linux/macOS one-click venv setup & reproduction runner
├── src/
│   ├── v7_align.py                            # V7 label-free reference conditioning, Generalized Procrustes (GPA) & diagnostics
│   ├── proposed.py                            # Core local factorization, Procrustes alignment, dual O(Nr^2) & matrix-free clipped solvers
│   ├── baselines.py                           # Historical Centralized, Nyström & DML baselines
│   ├── kernels.py                             # Gaussian RBF kernel & distributed bandwidth aggregation
│   ├── real_data.py                           # Distributed exact Z-score standardization & label-free feature-shift splitter
│   ├── spectral.py                            # Normalized Laplacian eigensolvers & row-normalized k-means
│   ├── data.py                                # Synthetic generators & partitioners
│   └── metrics.py                             # Hungarian ACC, ARI, NMI & CostTracker
├── experiments/
│   ├── llfa_v7/                               # Current LLFA V7 reproduction, audit, plotting & manifest suite
│   │   ├── preregistration.json               # Frozen hypotheses, seed splits & selection rules locked prior to seeds 200..229
│   │   ├── offline_guard.py                   # Socket-level --offline enforcement & atomic file writers
│   │   ├── audit_krylov.py                    # Offline Theorem 3 block-Krylov bracket vs. Lanczos top-r excess audit
│   │   ├── checker.py                         # Two-layer schema, formula-invariant & keyed baseline verifier (`python -O` safe)
│   │   ├── check_v7.py                        # `reproduce.py --mode check-v7` implementation
│   │   ├── smoke_v7.py                        # `reproduce.py --mode smoke-v7` implementation
│   │   ├── paper_v7.py                        # `reproduce.py --mode paper-v7` full offline benchmark driver
│   │   ├── figures_v7.py                      # `reproduce.py --mode figures-v7` parameterized PDF & manifest exporter
│   │   ├── large_v7.py                        # `reproduce.py --mode large-v7` external dataset cache & benchmark driver
│   │   └── manifests/                         # Immutable gzipped reference manifests for V6 & V7 verification
│   ├── llfa_v6/                               # Preserved V6 scripts (`run.py --check` / `--output`)
│   └── stage1_check.py .. stage9_mnist_colab.py # Preserved historical LLSA Stages 1–9 & supplementary drivers
├── results/
│   ├── llfa_v7/                               # Committed V7 offline & large-scale CSV tables
│   ├── llfa_v6/                               # Preserved V6 tables (18 CSVs pinned at 1051565)
│   └── stage5a_* .. supplementary/            # Preserved historical LLSA CSV/Markdown/PDF archives (pinned at 1e375bb)
├── results_manifest.csv                       # Bidirectional claim -> CSV key -> formula -> paper location index
├── tests/
│   ├── test_v7_unit.py                        # V7 gauge invariance, polar/switching bounds, symmetry, GPA, anti-leakage & offline tests
│   ├── test_v7_guard.py                       # Negative fault-injection tests (row delete/dup, NaN/Inf, ARI edit, formula tampering)
│   ├── test_paper_reporting.py                # Historical Stage 6–8b reporting regression tests
│   └── test_supplementary.py                  # Historical Tables 13 & 16 SHA-256 & latent-angle regression tests
├── reproduce.py                               # Unified CLI entrypoint (`check-v7`, `smoke-v7`, `paper-v7`, `figures-v7`, `large-v7` + legacy)
├── requirements-v7.txt                        # Locked Python 3.12 dependency file for V7 reproduction
├── requirements.txt                           # Legacy dependency range file (preserved)
├── pyproject.toml                             # Package metadata & optional `[v7]` locked extras
└── LICENSE                                    # MIT License
```

---

## Historical Reproduction Entrypoints (V6 & Earlier LLSA Stages)

All historical scripts and CSV archives remain intact:

- **V6 revision scripts (`1051565`)**: see [`experiments/llfa_v6/README.md`](experiments/llfa_v6/README.md) (`python experiments/llfa_v6/run.py --check` or `--output ../llfa-v6-rerun`).
- **Historical LLSA Stages 1–8b (`1e375bb`)**:
  - Offline built-in unit checks only (no USPS download):
    ```bash
    python -u -m experiments.stage1_check
    python -u -m experiments.stage2_check
    python -u -m experiments.stage3_check
    python -u -m experiments.stage4_check
    python -u -m experiments.stage6_real_datasets --only-tests --datasets wine breast_cancer digits
    python -u -m experiments.stage8b_tier2_fixes --only-tests
    python -m unittest discover -s tests -v
    ```
  - Full historical Stage 1–8b suite (fetches USPS into `data_cache/usps.npz` on first run): `python reproduce.py --mode all`, followed by `python -m experiments.run_supplementary_simulations --summarize-only` and `python -m experiments.export_english_sync_tables`.

---

## License

Released under the [MIT License](LICENSE).
