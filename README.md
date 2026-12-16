# Distributed Spectral Clustering via Local Low-Rank Space Alignment (LLSA)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Reproducibility](https://img.shields.io/badge/Reproducibility-Fixed%20seeds-0072B2)](#quick-start--one-command-reproduction)
[![Unit Tests](https://img.shields.io/badge/Unit%20Tests-Passing%20(%3C1e--12%20Precision)-success)](#unit-tests--mathematical-sanity-checks)

Official reference implementation and reproducible benchmark suite for **Distributed Spectral Clustering via Local Low-Rank Space Alignment (LLSA)**.

LLSA enables $m$ distributed nodes to collaboratively perform global normalized spectral clustering in **a single communication round** **without sharing raw private feature vectors**. Each worker extracts rank-$r$ local spectral coordinates on its private shard augmented with a tiny public anchor set $A$ ($a = 2K$), uploads only low-dimensional coordinates, aligns arbitrary local orthogonal bases on the server via closed-form **Orthogonal Procrustes Alignment**, and solves global Ng–Jordan–Weiss (NJW) spectral clustering in **$O(Nr^2)$ time and $O(Nr)$ memory** via an algebraically exact dual formulation.

---

## Reproduction notes

Read the [archive and rerun comparison](results/reproduction/README.md) before comparing numbers across machines. It documents the narrow-kernel sensitivity in Figure 2, the [fixed-initialization Stage 6 rerun](results/reproduction/stage6_fixed_v0.csv), the initial-vector change for USPS NoAlign, and the sources of the timings in Tables 11 and 14. Original measurements are retained. Run experiments in a separate checkout to keep those files intact.

## Key Highlights & Empirical Findings

1. **Paired alignment benchmark**. With the same local factors and a fixed eigensolver initial vector, LLSA B improved ACC, ARI and NMI over NoAlign in all 40 dataset–seed pairs. Across the four datasets, its mean ARI gain over ordinary whitening with row normalization was 0.0031.
2. **Exact Dual $O(Nr^2)$ Scalability (`< 1e-12` Equivalence)**: Without materializing the $N \times N$ global affinity matrix $\hat{K} = \hat{\Phi}\hat{\Phi}^\top$, the dual solver (`server_sc_dual`, Version B) matches the explicit $O(N^2)$ solver (`server_sc_explicit`, Version A unclipped) to machine precision (`max eigenvalue diff = 4.44e-16`, `subspace diff = 1.68e-15`). At $N = 10,000, m = 10$, Version B reduces server peak memory by **$97\times$** (`24.73 MB` vs. `2,400.16 MB`) and accelerates parallel wall-clock execution by **$33.4\times$** (`69.8 ms` vs. `2,333.2 ms`).
3. **Superior Accuracy–Communication Pareto Frontier**: On **USPS** ($N_0 = 9,298, d = 256, K = 10$), LLSA uploads only **3.95%** of centralized raw-feature scalars (`93,780` vs. `2,375,168`) while matching centralized spectral clustering within `0.002` ACC (`0.700` vs. `0.702`) and `0.003` ARI (`0.588` vs. `0.591`) at **$27.3\times$ faster** parallel runtime (`0.60 s` vs. `16.27 s`). Even when Distributed Landmark/Codeword (DML) budget is scaled up to $c = 80$ codewords/node (`102,400` scalars, exceeding LLSA) or same-rank Nyström ($r = 10$) is given $5\times$ more shared landmarks ($a = 100$, `+128,000` anchor-broadcast scalars), both (`DML: ACC = 0.691, ARI = 0.561`; `Nyström a=100: ACC = 0.690, ARI = 0.570`) remain below LLSA at $a = 20$.
4. **Distributed standardization**. For Wine and Breast Cancer, workers upload sample counts, coordinate sums and squared sums to reproduce centralized standardization. These statistics and the uploaded factors carry information about the data. The protocol provides no formal privacy guarantee.
5. **Numerical diagnostics**. Singular-value ratios measure anchor conditioning. The switching experiment invokes explicit clipping when the maximum eigenvalue exceeds 1.01 or a degree is nonpositive. Stage 8b separately verifies the matrix-free clipped solver against explicit clipping.

---

## Visual Overview of Main Results

<p align="center">
  <img src="results/paper_figures/Fig_real_ablation_and_acc.png" width="96%" alt="5-Way Same-Factor Paired Ablation and Main-Protocol Accuracy"/>
</p>

<p align="center">
  <img src="results/paper_figures/Fig_usps_pareto.png" width="96%" alt="USPS ARI vs core uplink and total two-way communication"/>
</p>

<p align="center">
  <img src="results/paper_figures/Fig_scaling_nodes_samples.png" width="96%" alt="Multi-Node and Large-Sample Scalability"/>
</p>

<p align="center">
  <img src="results/paper_figures/Fig_hard_geometry_and_cliff.png" width="96%" alt="Hard Geometry Clipping Recovery and Narrow-Kernel Sensitivity"/>
</p>

<p align="center">
  <img src="results/paper_figures/Fig_rank_and_highdim.png" width="96%" alt="Rank Sensitivity and High-Dimensional Spectral Denoising"/>
</p>

---

## Repository Structure

```text
.
├── src/                                       # Core reusable library (shared across all synthetic & real experiments)
│   ├── kernels.py                             # Gaussian RBF kernel & distributed weighted median/mean bandwidth estimation
│   ├── proposed.py                            # LLSA: local factorization, Procrustes alignment, dual O(Nr^2), matrix-free O(Nr+BN) & explicit O(N^2) solvers
│   ├── baselines.py                           # Baselines: Centralized SC, Distributed Nyström (rank-r & full-a), Distributed DML
│   ├── spectral.py                            # Normalized Laplacian eigensolvers (dense eigh / sparse eigsh) & row-norm K-Means
│   ├── data.py                                # Synthetic generators, IID/imbalanced/label-skew splitters & anchor samplers
│   ├── real_data.py                           # Real-data loaders, auto-cached USPS fetcher, exact distributed Z-score & feature-shift split
│   └── metrics.py                             # Hungarian ACC, ARI, NMI, kernel reconstruction errors & wall-clock CostTracker
├── experiments/                               # Self-contained reproducible experiment & plotting modules
│   ├── stage1_check.py                        # Stage 1: Data splitting, bandwidth & error baseline checks
│   ├── stage2_check.py                        # Stage 2: Dual vs. dense eigensolver & baseline verification
│   ├── stage3_check.py                        # Stage 3: Orthogonal Procrustes alignment & subspace diagnostics check
│   ├── stage4_check.py                        # Stage 4: 60/60 exact equivalence (<1e-12) between Version A (unclipped) & Version B
│   ├── stage5a_benchmark.py                   # Stage 5a: Controlled synthetic benchmark
│   ├── stage5b_hard_scenarios.py              # Stage 5b: Overlapping clusters, non-convex manifolds (Moons/Circles) & label skew
│   ├── stage5c_multinode.py                   # Stage 5c: Multi-node scaling (m = 2, 5, 10) & reference-node selection
│   ├── stage5d_largescale.py                  # Stage 5d: Large-scale scaling (N = 2,000 / 5,000 / 10,000) runtime & RAM profiling
│   ├── stage5e_sensitivity_and_highdim.py     # Stage 5e: Anchor count (a=3..40), rank r, node imbalance & high-dim (d=50, 100)
│   ├── stage6_real_datasets.py                # Stage 6: Unified real-world evaluation (Wine, Breast Cancer, Digits, USPS) + 4 unit tests
│   ├── stage7_review_rebuttal.py              # Stage 7: Same-factor paired ablations, per-seed AutoSwitch & directional comm accounting
│   ├── stage8_reviewer_checks.py              # Stage 8: Ordinary whitening isolation, fixed-anchor rank control, fixed-sigma ref checks & bounds
│   ├── stage8b_tier2_fixes.py                 # Stage 8b: Matrix-free clipped LinearOperator verification, tightened Prop 3 bounds & USPS Nyström sweep
│   ├── stage9_mnist_colab.py                  # Stage 9: Full 70,000-sample MNIST scalability benchmark (--smoke-test supported locally)
│   ├── run_supplementary_simulations.py       # Tables 13 & 16: shift and anchor benchmarks
│   ├── export_table13.py                      # Legacy filename for the Table 14 AutoSwitch timing export
│   ├── export_english_sync_tables.py          # English manuscript results index, Tables 3–16
│   └── generate_paper_figures.py              # Zero-hardcoding figure generator (.pdf + 300 DPI .png) & final numerical ledger builder
├── results/                                   # Persisted CSV logs, Markdown benchmark reports & camera-ready figures
│   ├── stage5a_*.csv / .md                    # Stage 5a raw & aggregated results
│   ├── stage5b_*.csv / .md                    # Stage 5b hard-manifold & boundary diagnostics
│   ├── stage5c_*.csv / .md                    # Stage 5c multi-node scalability & singular-value health logs
│   ├── stage5d_*.csv / .md                    # Stage 5d large-scale runtime & peak memory benchmarks
│   ├── stage5e_*.csv / .md                    # Stage 5e sensitivity & high-dimensional results
│   ├── stage6_real_datasets_refined.csv / .md # Stage 6 complete 4-dataset × 4-regime benchmark results
│   ├── stage7_rebuttal/                       # Stage 7 paired ablations, per-seed AutoSwitch & perturbation diagnostics
│   ├── stage8_reviewer/                       # Stage 8 whitening, controlled-rank, reference-node & Prop 3–4 bound CSVs
│   ├── stage8b_tier2/                         # Stage 8b matrix-free RAM profile, tightened cross-block bounds & USPS Nyström sweep CSVs
│   ├── stage9_mnist_colab/                    # Stage 9 MNIST scalability smoke / Colab outputs
│   ├── supplementary/                        # Shift and anchor results, per seed and aggregated
│   ├── paper_tables_english_sync.md           # English manuscript Tables 3–16
│   └── paper_figures/                         # Publication-grade figures & authoritative numerical ledger
│       ├── Fig_hard_geometry_and_cliff.pdf / .png
│       ├── Fig_scaling_nodes_samples.pdf / .png
│       ├── Fig_rank_and_highdim.pdf / .png
│       ├── Fig_real_ablation_and_acc.pdf / .png
│       ├── Fig_usps_pareto.pdf / .png
│       ├── Fig_real_stress_and_alarm.pdf / .png
│       ├── Fig_ablation_real.pdf / .png
│       ├── Fig_sensitivity_and_boundaries.pdf / .png
│       ├── stage6_paired_ablation_40seeds.csv
│       └── paper_tables_summary.md            # Complete zero-blank numerical ledger for paper tables
├── tests/
│   └── test_supplementary.py                  # Regression & latent-angle unit checks for Tables 13 & 16
├── reproduce.py                               # Unified one-command CLI reproduction runner
├── requirements.txt                           # Scientific Python dependencies
├── pyproject.toml                             # Standard Python package configuration
└── LICENSE                                    # MIT License
```

---

## Environment Setup

- **Operating Systems**: Linux, macOS, Windows (or Google Colab)
- **Python**: `>= 3.10` (benchmarked on Python `3.14` with `numpy==2.4.6`, `scipy==1.17.1`, `scikit-learn==1.9.1`, `matplotlib==3.10.9`)

```bash
git clone https://github.com/12313Q2312/Distributed-Spectral-Clustering-via-Local-Low-Rank-Space-Alignment.git
cd Distributed-Spectral-Clustering-via-Local-Low-Rank-Space-Alignment

# Optional: create an isolated virtual environment
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

> **Dataset Note**: `Wine`, `Breast Cancer (WDBC)`, and `Digits` ship built-in with `scikit-learn` (zero network access needed). On the first run of Stage 6, `USPS` ($N_0 = 9,298, d = 256$) is automatically fetched from the official NTU LIBSVM repository (with automatic OpenML fallback) and cached locally at `data_cache/usps.npz`.

---

## Quick Start & One-Command Reproduction

All scripts automatically set `OMP_NUM_THREADS=1` prior to importing BLAS/OpenMP backends to ensure clean, contention-free wall-clock timing comparisons.

### 1. Unit Tests & Mathematical Sanity Checks (~20 seconds)

Run this first after cloning to verify installation, exact `Version A / Version B` algebraic equivalence (`< 1e-12`), Hungarian `ACC` permutation invariance, anchor-evaluation zero overlap, and exact distributed Z-score standardization (`< 1e-12`):

```bash
python reproduce.py --mode verify
```

Or run only the 4 mandatory Stage 6 acceptance unit tests (~4 seconds):

```bash
python -u -m experiments.stage6_real_datasets --only-tests
```

### 2. Regenerate All Publication Figures & Numerical Ledger (~5 seconds)

Use the archived CSVs to export vector `.pdf` + `300 DPI .png` figures and `results/paper_figures/paper_tables_summary.md`:

```bash
python reproduce.py --mode figures
python -m experiments.export_english_sync_tables
python -m unittest discover -s tests -v
```

### 3. Reproduce Synthetic Benchmarks (Stages 5a–5e)

Run the entire synthetic suite at once:

```bash
python reproduce.py --mode synthetic
```

Or execute individual stages independently:

```bash
python -u -m experiments.stage5a_benchmark
python -u -m experiments.stage5b_hard_scenarios
python -u -m experiments.stage5c_multinode
python -u -m experiments.stage5d_largescale
python -u -m experiments.stage5e_sensitivity_and_highdim
```

### 4. Reproduce Real-World Public Dataset Experiments (Stage 6)

Runs `Wine`, `Breast Cancer`, `Digits`, and `USPS` across 4 regimes (`random/feature_shift` $\times$ `s=1.0/0.5`) $\times$ 10 seeds (`0..9`), including automatic $\lambda_{\max} > 1.01$ `clip_zero` fallback diagnostics and the USPS high-budget DML (`c = 20, 50, 80`) Pareto study:

```bash
python reproduce.py --mode real
# Or run specific datasets only, e.g.:
# python -u -m experiments.stage6_real_datasets --datasets wine breast_cancer digits
```

### 5. Reproduce Reviewer Rebuttal, Tightened Bounds & MNIST Smoke Check (Stages 7–9)

```bash
python reproduce.py --mode review
python -m experiments.stage9_mnist_colab --smoke-test
```

To export Table 14 (AutoSwitch) from the archived timings, run `python -m experiments.export_table13` on a clean checkout. Rerunning Stage 7 replaces the timing source. The export records its SHA-256 and reports savings relative to Always_A.

Figure 6(b) and Table 11 count bandwidth statistics ($2m$), bandwidth replies ($m$), anchor unicasts ($mad$ where applicable) and both main-stage directions. Final labels are excluded. The historical Stage 8b CSV excludes the replies. The plotting and reporting code adds them once. LLSA on USPS therefore uses 119,395 scalars. The Nyström sweep holds out $a$ landmarks, so the private sample count varies with $a$.

The [full MNIST run](results/stage9_mnist_colab/summary.md) used `python -m experiments.stage9_mnist_colab --seeds 0 1 2` in Colab. Centralized was excluded by design. Its OOM label is an estimate. The smoke test writes only to `smoke/`.

### 6. Supplementary shift and anchor benchmarks (Tables 13 and 16)

The English manuscript now numbers AutoSwitch as Table 14 and MNIST as Table 15. The older filename `export_table13.py` and the Stage 7 timing paths are preserved for compatibility. They do not generate the bandwidth experiment.

```bash
# Recompute just Tables 13 and 16, keeping the checked-in results untouched.
python -m experiments.run_supplementary_simulations --output-dir ./new-supplementary
# Rebuild the summaries from the checked-in per-seed CSVs without loading any dataset.
python -m experiments.run_supplementary_simulations --summarize-only
# Check the archives, stage controls and an independent latent-space calculation.
python -m unittest discover -s tests -p "test_supplementary.py" -v
```

See the [protocol](results/supplementary/README.md), [summary](results/supplementary/supplementary_simulations_summary.md) and [reference environment](results/supplementary/environment.json). Omitting both flags regenerates these experiments in `results/supplementary/`. This series supersedes the supplementary values in earlier drafts. It runs separately from the original stage runner.

### 7. Reproduce the study locally

Run the commands below in order from a fresh checkout. The first command runs Stages 1–8b and the figures. The following commands regenerate the supplementary tables and smoke results, refresh the timing summaries and export the combined index. Table 15 uses the archived full MNIST run. The smoke test downloads the dataset on the first run.

```bash
python reproduce.py --mode all
python -m experiments.run_supplementary_simulations
python -m experiments.stage9_mnist_colab --smoke-test
python -m experiments.export_english_sync_tables
python -m unittest discover -s tests -v
```

---

## Summary of Main Real-World Results (`random, s = 1.0`, $m = 5, r = K, a = 2K$, 10 Seeds)

Public anchors ($a = 2K$) are held out independently prior to node partitioning and strictly excluded from the private evaluation set ($N = N_0 - 2K$). Full tables including stress tests are available in [`results/paper_figures/paper_tables_summary.md`](results/paper_figures/paper_tables_summary.md).

| Dataset ($N, d, K$) | Method | ACC | ARI | NMI | Main Upload Scalars | vs. Centralized | Parallel Time (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Wine** ($172, 13, 3$) | Centralized SC (Upper Bound) | 0.974 ± 0.004 | 0.918 ± 0.013 | 0.894 ± 0.017 | 2,236 | 100.00% | 10.9 |
| | **LLSA (Proposed, Ver. B, $r=3$)** | **0.962 ± 0.010** | **0.885 ± 0.029** | **0.859 ± 0.032** | **606** | **27.10%** | **9.1** |
| | LLSA (Unaligned Ablation) | 0.795 ± 0.063 | 0.502 ± 0.113 | 0.515 ± 0.091 | 606 | 27.10% | 9.3 |
| | Nyström (Rank $r=3$) | 0.794 ± 0.111 | 0.532 ± 0.176 | 0.565 ± 0.136 | 516 | 23.08% | 9.3 |
| | DML ($c=20$/node, 100 pts) | 0.962 ± 0.015 | 0.884 ± 0.042 | 0.858 ± 0.044 | 1,300 | 58.14% | 14.2 |
| **Breast Cancer** ($565, 30, 2$) | Centralized SC (Upper Bound) | 0.923 ± 0.001 | 0.713 ± 0.003 | 0.592 ± 0.003 | 16,950 | 100.00% | 50.2 |
| | **LLSA (Proposed, Ver. B, $r=2$)** | **0.924 ± 0.005** | **0.716 ± 0.016** | **0.596 ± 0.017** | **1,170** | **6.90%** | **9.2** |
| | LLSA (Unaligned Ablation) | 0.639 ± 0.085 | 0.096 ± 0.121 | 0.067 ± 0.088 | 1,170 | 6.90% | 9.7 |
| | Nyström (Rank $r=2$) | 0.775 ± 0.098 | 0.333 ± 0.192 | 0.258 ± 0.163 | 1,130 | 6.67% | 7.9 |
| | DML ($c=20$/node, 100 pts) | 0.732 ± 0.051 | 0.191 ± 0.107 | 0.218 ± 0.095 | 3,000 | 17.70% | 13.0 |
| **Digits** ($1777, 64, 10$) | Centralized SC (Upper Bound) | 0.782 ± 0.005 | 0.652 ± 0.003 | 0.725 ± 0.002 | 113,728 | 100.00% | 1345.4 |
| | **LLSA (Proposed, Ver. B, $r=10$)** | **0.778 ± 0.010** | 0.641 ± 0.013 | 0.708 ± 0.012 | **18,770** | **16.50%** | 87.3 |
| | LLSA (Unaligned Ablation) | 0.315 ± 0.032 | 0.118 ± 0.020 | 0.215 ± 0.026 | 18,770 | 16.50% | 112.4 |
| | Nyström (Rank $r=10$) | 0.713 ± 0.045 | 0.561 ± 0.045 | 0.651 ± 0.033 | 17,770 | 15.62% | 70.9 |
| | DML ($c=20$/node, 100 pts) | 0.748 ± 0.040 | **0.647 ± 0.027** | **0.738 ± 0.011** | 6,400 | 5.63% | 28.7 |
| **USPS** ($9278, 256, 10$) | Centralized SC (Upper Bound) | 0.702 ± 0.000 | 0.591 ± 0.001 | 0.657 ± 0.000 | 2,375,168 | 100.00% | 16269.0 |
| | **LLSA (Proposed, Ver. B, $r=10$)** | **0.700 ± 0.003** | **0.588 ± 0.003** | 0.654 ± 0.004 | **93,780** | **3.95%** | 595.7 |
| | LLSA (Unaligned Ablation) | 0.618 ± 0.034 | 0.455 ± 0.049 | 0.530 ± 0.043 | 93,780 | 3.95% | 901.5 |
| | Nyström (Rank $r=10, a=20$) | 0.618 ± 0.040 | 0.479 ± 0.024 | 0.560 ± 0.009 | 92,780 | 3.91% | 342.0 |
| | Nyström (Rank $r=10, a=50$) | 0.666 ± 0.041 | 0.536 ± 0.027 | 0.610 ± 0.023 | 92,480 | 3.89% | 254.5 |
| | Nyström (Rank $r=10, a=100$) | 0.690 ± 0.022 | 0.570 ± 0.032 | 0.639 ± 0.027 | 91,980 | 3.87% | 271.7 |
| | Nyström (Full Anchor $a=20$) | 0.680 ± 0.021 | 0.548 ± 0.031 | 0.614 ± 0.027 | 185,560 | 7.81% | 305.1 |
| | DML ($c=20$/node, 100 pts) | 0.658 ± 0.034 | 0.535 ± 0.042 | 0.622 ± 0.028 | 25,600 | 1.08% | 158.6 |
| | DML ($c=50$/node, 250 pts) | 0.682 ± 0.025 | 0.555 ± 0.035 | 0.657 ± 0.016 | 64,000 | 2.69% | 262.3 |
| | DML ($c=80$/node, 400 pts) | 0.691 ± 0.010 | 0.561 ± 0.020 | **0.667 ± 0.007** | 102,400 | 4.31% | 365.2 |

---

## Manuscript Tables & Figures Reproduction Map

The table below maps every empirical table (**Tables 3–16**) and data figure (**Figs. 2–7**) in the English manuscript to its exact one-command reproduction entrypoint and archived CSV/PDF artifacts under `results/` (note that **Tables 1–2** and **Fig. 1** are methodological summaries and a TikZ protocol schematic embedded directly in the LaTeX source). The [combined results index](results/paper_tables_english_sync.md) synchronizes Tables 3–16 programmatically from these CSVs.

| Manuscript Item | Description | One-Command Reproduction | Archived CSV / Artifact Path(s) |
| :--- | :--- | :--- | :--- |
| **Table 3** | Synthetic 3-cluster alignment ablation & missing-cluster anchor coverage ($N=180, m=2, r=k=3, a=6$, 10 seeds) | `python -u -m experiments.stage5a_benchmark` | `results/stage5a_summary.csv`, `results/stage5a_raw.csv` |
| **Table 4** | Audit of Propositions 3–4 deterministic perturbation chain ($\beta, e_i, \tau_{i,XA}, B_{\mathrm{ker}}, \delta, \xi, \xi_{\mathrm{prop}}, \|\sin\Theta\|_2$, 30 trials) | `python -u -m experiments.stage8_reviewer_checks` and `python -u -m experiments.stage8b_tier2_fixes` | `results/stage8b_tier2/prop3_tight_bounds.csv`, `results/stage8_reviewer/bound_nodes.csv`, `results/stage8_reviewer/bounds.csv` |
| **Table 5** | Overlapping Gaussians ($s=0.5$), narrow-kernel nonconvex manifolds (Moons & Circles, $s=0.15$), and matrix-free blockwise clipping equivalence | `python -u -m experiments.stage5b_hard_scenarios` and `python -u -m experiments.stage8b_tier2_fixes` | `results/stage5b_summary.csv`, `results/stage8b_tier2/matrix_free_clipped_verification.csv` |
| **Fig. 2** | (a) Missing-cluster manifold clipping recovery and (b) narrow-kernel weakest anchor ratio $\rho_{\mathrm{axis}}$ sweep ($s \in \{0.50, 0.30, 0.20, 0.12\}$) | `python -u -m experiments.stage5b_hard_scenarios` then `python reproduce.py --mode figures` | `results/stage5b_summary.csv`, `results/stage5b_boundary_diag.csv`, `results/paper_figures/Fig_hard_geometry_and_cliff.pdf` (`.png`) |
| **Table 6** | 10,000-sample dual vs. explicit scalability, peak RAM, and main-stage scalar breakdown ($N=10{,}000, m=10, r=k=3, a=10$) | `python -u -m experiments.stage5d_largescale` | `results/stage5d_summary.csv` |
| **Fig. 3** | (a,b) Worker-count scaling ($m \in \{2,5,10\}, N=900$) and (c,d) sample-size parallel runtime & peak RAM ($N \in \{2{,}000, 5{,}000, 10{,}000\}, m=5$) | `python -u -m experiments.stage5c_multinode`, `python -u -m experiments.stage5d_largescale`, then `python reproduce.py --mode figures` | `results/stage5c_summary.csv`, `results/stage5c_health_and_ref.csv`, `results/stage5d_summary.csv`, `results/paper_figures/Fig_scaling_nodes_samples.pdf` (`.png`) |
| **Table 7** | High-dimensional clustering & main-stage two-way scalar budget ($N=1{,}000, d \in \{50, 100\}, m=5, r=k=3, a=10$) | `python -u -m experiments.stage5e_sensitivity_and_highdim` | `results/stage5e_sub4_highdim.csv` |
| **Fig. 4** | (a) Local truncation rank sensitivity ($r \in \{3,4,5,6,8\}, a=20$) and (b) noisy high-dimensional accuracy ($d \in \{50, 100\}$) | `python -u -m experiments.stage5e_sensitivity_and_highdim` then `python reproduce.py --mode figures` | `results/stage5e_sub2_rank.csv`, `results/stage5e_sub4_highdim.csv`, `results/stage5e_sub1_anchors.csv`, `results/stage5e_sub3_imbalance.csv`, `results/paper_figures/Fig_rank_and_highdim.pdf` (`.png`) |
| **Table 8** | Main public-dataset benchmark on balanced random splits (Wine, Breast Cancer, Digits, USPS; $s=1, m=5, r=k, a=2k$, 10 seeds; fixed `eigsh` $v_0=\mathbf{1}$) | `python -u -m experiments.stage6_real_datasets` and `python -u -m experiments.stage7_review_rebuttal` | `results/stage6_real_datasets_refined.csv`, `results/stage7_rebuttal/stage7_same_factor_main_40seeds.csv` |
| **Table 9 (a,b) & Fig. 5 (a,b)** | Same-factor 5-way paired ablation (40 runs isolating alignment, plain whitening, and degree weighting), fixed-anchor $r=k+2$ control, and main ACC bars | `python -u -m experiments.stage7_review_rebuttal`, `python -u -m experiments.stage8_reviewer_checks`, then `python reproduce.py --mode figures` | `results/stage7_rebuttal/stage7_same_factor_main_40seeds.csv`, `results/stage8_reviewer/whitening.csv`, `results/stage8_reviewer/controlled_rank.csv`, `results/stage7_rebuttal/stage7_same_factor_rkplus2.csv`, `results/paper_figures/Fig_real_ablation_and_acc.pdf` (`.png`) |
| **Table 10** | Directional scalar communication breakdown (init upload, main upload, and main download on $N=10^4$ synthetic and USPS) | `python -u -m experiments.stage6_real_datasets` and `python -u -m experiments.export_english_sync_tables` | `results/stage6_real_datasets_refined.csv`, `results/stage5d_summary.csv`, `results/paper_tables_english_sync.md` |
| **Table 11 & Fig. 6 (a,b)** | USPS accuracy vs. (a) main upload and (b) two-way communication incl. initialization (DML $c \in \{20,50,80\}$ & rank-10 Nyström $a \in \{20,50,100\}$) | `python -u -m experiments.stage6_real_datasets`, `python -u -m experiments.stage8b_tier2_fixes`, then `python reproduce.py --mode figures` | `results/stage6_real_datasets_refined.csv`, `results/stage8b_tier2/usps_nystrom_sweep.csv`, `results/stage8b_tier2/usps_nystrom_sweep_per_seed.csv`, `results/paper_figures/Fig_usps_pareto.pdf` (`.png`) |
| **Table 12** | Breast Cancer feature-shift fixed-bandwidth control & reference-worker rotation diagnostics ($b \in \{0..4\}$ and per-seed oracle) | `python -u -m experiments.stage8_reviewer_checks` | `results/stage8_reviewer/fixed_bandwidth.csv`, `results/stage8_reviewer/reference_nodes.csv`, `results/stage8_reviewer/best_reference.csv` |
| **Table 13** | Partition-invariant RMS moment bandwidth ($\sigma_{\mathrm{inv}}$ vs. $\sigma_{\mathrm{local}}$) and offline RKHS local subspace principal angles across IID, moderate, and severe shifts | `python -m experiments.run_supplementary_simulations --output-dir ./new-supplementary` (verify/rebuild summaries: `python -m experiments.run_supplementary_simulations --summarize-only`) | `results/supplementary/table13_per_seed.csv`, `results/supplementary/table13_summary.csv`, `results/supplementary/supplementary_simulations_summary.md` |
| **Table 14 & Fig. 7 (a,b)** | Mean ARI under single and combined stress (Fig. 7). Per-seed AutoSwitch and alarm subsets with timings (Table 14) | `python -m experiments.export_table13` (full Stage 7 rerun: `python -u -m experiments.stage7_review_rebuttal`) and `python reproduce.py --mode figures` | `results/stage7_rebuttal/stage7_autoswitch_per_seed.csv`, `results/stage7_rebuttal/table13_timings.csv`, `results/stage7_rebuttal/table13_timings.md`, `results/stage7_rebuttal/stage7_single_stress_summary.csv`, `results/paper_figures/Fig_real_stress_and_alarm.pdf` (`.png`) |
| **Table 15** | Full-scale MNIST scalability benchmark ($N_0=70{,}000, N=69{,}980, d=784, m=20, k=r=10, a=20$, seeds `0..2`; plus 2,000-sample smoke check) | Full benchmark: `python -m experiments.stage9_mnist_colab --seeds 0 1 2`; Local smoke check: `python -m experiments.stage9_mnist_colab --smoke-test` | `results/stage9_mnist_colab/per_seed.csv`, `results/stage9_mnist_colab/summary.md` (smoke output: `results/stage9_mnist_colab/smoke/per_seed.csv`, `results/stage9_mnist_colab/smoke/summary.md`) |
| **Table 16** | Zero-real-sample anchor synthesis (held-out real, shrunken/unshrunk diagonal Gaussian, full-covariance Gaussian, Sobol box, and noisy centroids, 10 seeds) | `python -m experiments.run_supplementary_simulations --output-dir ./new-supplementary` (regression tests: `python -m unittest discover -s tests -p "test_supplementary.py" -v`) | `results/supplementary/table16_per_seed.csv`, `results/supplementary/table16_summary.csv`, `results/supplementary/environment.json` |
| **Tables 3–16 Sync Index** | Consolidated zero-hardcoding English manuscript table ledger built strictly from archived CSVs | `python -u -m experiments.export_english_sync_tables` | `results/paper_tables_english_sync.md`, `results/paper_figures/paper_tables_summary.md` |

---

## Reproducibility & Determinism Protocol

- **Random Number Generation**: Every data generator, distributed partitioner, anchor sampler, bandwidth estimator, and K-Means initializer uses explicit `numpy.random.default_rng(seed)` / `random_state=seed` streams (`seeds = 0..9` for Stage 6 real datasets, with Stage 5a using 2026 + repetition for generation and the repetition for clustering; `seeds = 0..4` / `0..2` for Stage 5d large-scale memory profiling).
- **Hardware & Timing**: Original Stage 5–8b wall-clock runtimes were measured on a single consumer Windows x86_64 CPU workstation (`OMP_NUM_THREADS=1`) using `time.perf_counter()`, decomposing execution into `max_worker_time` (simulated parallel local stage) + `server_time` = `parallel_wall_clock_time`. Peak memory is tracked via Python `tracemalloc`.

---

## License

Released under the [MIT License](LICENSE).
