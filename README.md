# Distributed Spectral Clustering via Local Low-Rank Space Alignment (LLSA)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Reproducibility](https://img.shields.io/badge/Reproducibility-100%25%20Deterministic%20Seeds-0072B2)](#quick-start--one-command-reproduction)
[![Unit Tests](https://img.shields.io/badge/Unit%20Tests-Passing%20(%3C1e--12%20Precision)-success)](#unit-tests--mathematical-sanity-checks)

Official reference implementation and reproducible benchmark suite for **Distributed Spectral Clustering via Local Low-Rank Space Alignment (LLSA)**.

LLSA enables $m$ distributed nodes to collaboratively perform global normalized spectral clustering in **a single communication round** **without sharing raw private feature vectors**. Each worker extracts rank-$r$ local spectral coordinates on its private shard augmented with a tiny public anchor set $A$ ($a = 2K$), uploads only low-dimensional coordinates, aligns arbitrary local orthogonal bases on the server via closed-form **Orthogonal Procrustes Alignment**, and solves global Ng–Jordan–Weiss (NJW) spectral clustering in **$O(Nr^2)$ time and $O(Nr)$ memory** via an algebraically exact dual formulation.

---

## Key Highlights & Empirical Findings

1. **Basis Ambiguity Elimination (40/40 Paired Wins)**: Direct concatenation of unaligned local spectral embeddings fails catastrophically due to arbitrary orthogonal rotations and ARPACK/Lanczos eigenvector sign flips. Orthogonal Procrustes alignment achieves **40/40 (100%) per-seed wins** across all four real-world benchmarks (**Wine**, **Breast Cancer**, **Digits**, **USPS**) on ACC, ARI, and NMI—and even guarantees `0.00e+00` deterministic invariance under random ARPACK initial-vector sign flips on USPS.
2. **Exact Dual $O(Nr^2)$ Scalability (`< 1e-12` Equivalence)**: Without materializing the $N \times N$ global affinity matrix $\hat{K} = \hat{\Phi}\hat{\Phi}^\top$, the dual solver (`server_sc_dual`, Version B) matches the explicit $O(N^2)$ solver (`server_sc_explicit`, Version A unclipped) to machine precision (`max eigenvalue diff = 4.44e-16`, `subspace diff = 1.68e-15`). At $N = 10,000, m = 10$, Version B reduces server peak memory by **$97\times$** (`24.73 MB` vs. `2,400.16 MB`) and accelerates parallel wall-clock execution by **$33.4\times$** (`69.8 ms` vs. `2,333.2 ms`).
3. **Superior Accuracy–Communication Pareto Frontier**: On **USPS** ($N_0 = 9,298, d = 256, K = 10$), LLSA uploads only **3.95%** of centralized raw-feature scalars (`93,780` vs. `2,375,168`) while matching centralized spectral clustering within `0.002` ACC (`0.700` vs. `0.702`) and `0.003` ARI (`0.588` vs. `0.591`) at **$27.3\times$ faster** parallel runtime (`0.60 s` vs. `16.27 s`). Even when Distributed Landmark/Codeword (DML) budget is scaled up to $c = 80$ codewords/node (`102,400` scalars, exceeding LLSA) or same-rank Nyström ($r = 10$) is given $5\times$ more shared landmarks ($a = 100$, `+128,000` anchor-broadcast scalars), both (`DML: ACC = 0.691, ARI = 0.561`; `Nyström a=100: ACC = 0.690, ARI = 0.570`) remain below LLSA at $a = 20$.
4. **Zero-Leakage Distributed Exact Z-Score Standardization**: For tabular datasets with heterogeneous feature scales (**Wine**, **Breast Cancer**), each node uploads only `2d + 1` sufficient statistics $(n_i, \sum x, \sum x^2)$, enabling the server to reconstruct exact global feature standardization (`max abs error = 5.06e-14 < 1e-12` vs. centralized `StandardScaler`) without leaking raw samples.
5. **Built-in Spectral Health Diagnostics & Matrix-Free Clipped Recovery**: Two zero-overhead server monitors—Procrustes singular-value ratios ($\gamma_r/\gamma_1$, $\gamma_{r-1}/\gamma_1$) and Perron–Frobenius eigenvalue bound ($\lambda_{\max}(G) > 1.01 \lor d_{\min} \le 0$)—flag narrow-bandwidth negative side-lobe regimes and trigger chunked `LinearOperator` non-negative clipping (`solve_clipped_matrix_free`), matching explicit $N \times N$ clipping to `< 1e-12` while keeping peak memory strictly $\mathcal{O}(Nr + BN)$ (`> 48×` RAM reduction).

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
  <img src="results/paper_figures/Fig_hard_geometry_and_cliff.png" width="96%" alt="Hard Geometry Clipping Recovery and Narrow-Kernel Sign-Flip Cliff"/>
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

Reads strictly from `results/*.csv` (zero hardcoded numbers) and exports vector `.pdf` + `300 DPI .png` figures and `results/paper_figures/paper_tables_summary.md`:

```bash
python reproduce.py --mode figures
# Equivalent direct module calls:
# python -u -m experiments.generate_paper_figures
# python -u -m experiments.export_english_sync_tables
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

The archived Stage 5–9 Figure 6(b) counts bandwidth statistics ($2m$), anchor unicasts ($mad$ where applicable), and main-stage uploads and downloads. The revised manuscript also counts $m$ bandwidth replies (5 values on USPS). Both conventions exclude final labels. The Nyström sweep holds out $a$ landmarks, so the private sample count varies with $a$.

The [full MNIST run](results/stage9_mnist_colab/summary.md) used `python -m experiments.stage9_mnist_colab --seeds 0 1 2` in Colab. Centralized was excluded by design. Its OOM label is an estimate. The smoke test writes only to `smoke/`.

### 6. Supplementary shift and anchor benchmarks (Tables 13 and 16)

The English manuscript now numbers AutoSwitch as Table 14 and MNIST as Table 15. The older filename `export_table13.py` and the Stage 7 timing paths are preserved for compatibility. They do not generate the bandwidth experiment.

```bash
# Recompute just Tables 13 and 16, keeping the checked-in results untouched.
python -m experiments.run_supplementary_simulations --output-dir /tmp/llsa-supplementary
# Rebuild the summaries from the checked-in per-seed CSVs without loading any dataset.
python -m experiments.run_supplementary_simulations --summarize-only
# Check the archives, stage controls and an independent latent-space calculation.
python -m unittest discover -s tests -p "test_supplementary.py" -v
```

See the [protocol](results/supplementary/README.md), [summary](results/supplementary/supplementary_simulations_summary.md) and [reference environment](results/supplementary/environment.json). Omitting both flags regenerates these experiments in `results/supplementary/`. This series supersedes the supplementary values in earlier drafts. It runs separately from the original stage runner.

### 7. Original reproduction workflow (Stages 1–8b + Figures)

```bash
python reproduce.py --mode all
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

## Manuscript tables and figures

The following mapping uses the revised English manuscript numbering. The [combined results index](results/paper_tables_english_sync.md) includes the supplementary benchmarks.

| Manuscript Item | Description | Authoritative CSV / Artifact Path(s) | Generating Module |
| :--- | :--- | :--- | :--- |
| **Table 3** | Synthetic 3-cluster alignment ablation & missing-cluster robustness | `results/stage5a_summary.csv` | `experiments.stage5a_benchmark` |
| **Table 4** | Measured and propagated bounds (`xi`, `xi_prop`, measured degree error retained) and tightened cross-block $\tau_{i,XA}$ bounds | `results/stage8b_tier2/prop3_tight_bounds.csv`, `results/stage8b_tier2/summary.md`, `results/stage8_reviewer/bounds.csv`, `results/stage8_reviewer/bound_nodes.csv` | `experiments.stage8b_tier2_fixes`, `experiments.stage8_reviewer_checks` |
| **Table 5 & Fig. 2** | Hard manifolds (Overlapping Gaussians, Moons, Circles), matrix-free clipping equivalence & narrow-kernel cliff | `results/stage5b_summary.csv`, `results/stage5b_boundary_diag.csv`, `results/stage8b_tier2/matrix_free_clipped_verification.csv`, `results/paper_figures/Fig_hard_geometry_and_cliff.pdf` | `experiments.stage5b_hard_scenarios`, `experiments.stage8b_tier2_fixes`, `experiments.generate_paper_figures` |
| **Table 6 & Fig. 3** | Multi-node scaling ($m=2,5,10$) & 10,000-sample parallel runtime / peak memory | `results/stage5c_summary.csv`, `results/stage5d_summary.csv`, `results/paper_figures/Fig_scaling_nodes_samples.pdf` | `experiments.stage5c_multinode`, `experiments.stage5d_largescale`, `experiments.generate_paper_figures` |
| **Table 7 & Fig. 4** | Local truncation rank $r \in \{3..8\}$ sensitivity & high-dimensional ($d=50, 100$) denoising | `results/stage5e_sub2_rank.csv`, `results/stage5e_sub4_highdim.csv`, `results/paper_figures/Fig_rank_and_highdim.pdf` | `experiments.stage5e_sensitivity_and_highdim`, `experiments.generate_paper_figures` |
| **Table 8 & Fig. 5b** | Main public dataset comparison (Wine, Breast Cancer, Digits, USPS; fixed `eigsh` $v_0=\mathbf{1}$) | `results/stage6_real_datasets_refined.csv`, `results/stage7_rebuttal/stage7_same_factor_main_40seeds.csv`, `results/paper_figures/Fig_real_ablation_and_acc.pdf` | `experiments.stage6_real_datasets`, `experiments.stage7_review_rebuttal` |
| **Table 9a/b & Fig. 5a** | Same-factor 5-way paired ablation (isolating ordinary whitening vs. degree weighting) & fixed-anchor $r=k+2$ control | `results/stage7_rebuttal/stage7_same_factor_main_40seeds.csv`, `results/stage8_reviewer/whitening.csv`, `results/stage8_reviewer/controlled_rank.csv`, `results/paper_figures/Fig_real_ablation_and_acc.pdf` | `experiments.stage7_review_rebuttal`, `experiments.stage8_reviewer_checks`, `experiments.generate_paper_figures` |
| **Table 10, 11 & Fig. 6** | USPS ARI vs. (a) core uplink and (b) two-way traffic including initialization (DML $c \in \{20,50,80\}$ + Nyström $r=10, a \in \{20,50,100\}$) | `results/stage6_real_datasets_refined.csv`, `results/stage8b_tier2/usps_nystrom_sweep.csv`, `results/stage7_rebuttal/summary.md`, `results/paper_figures/Fig_usps_pareto.pdf` | `experiments.stage8b_tier2_fixes`, `experiments.stage7_review_rebuttal`, `experiments.generate_paper_figures` |
| **Table 12** | Breast Cancer feature-shift fixed-bandwidth control & reference-node rotation diagnostics | `results/stage8_reviewer/fixed_bandwidth.csv`, `results/stage8_reviewer/reference_nodes.csv`, `results/stage8_reviewer/best_reference.csv` | `experiments.stage8_reviewer_checks` |
| **Table 13** | Partition-invariant RMS bandwidth and principal angles | [Per-seed data](results/supplementary/table13_per_seed.csv), [summary](results/supplementary/table13_summary.csv) | `experiments.run_supplementary_simulations` |
| **Table 14 & Fig. 7** | Dual-stress (`feature_shift, s=0.5`) per-seed `AutoSwitch` & alarmed/unalarmed paired subset evaluation | `results/stage7_rebuttal/stage7_autoswitch_per_seed.csv`, [timings CSV](results/stage7_rebuttal/table13_timings.csv), [timings table](results/stage7_rebuttal/table13_timings.md), `results/paper_figures/Fig_real_stress_and_alarm.pdf` | `experiments.export_table13`, `experiments.generate_paper_figures` |
| **Table 15 (MNIST Scalability)** | Full Colab run (70,000 samples, 69,980 private, 20 nodes, seeds 0–2) | [per-seed data](results/stage9_mnist_colab/per_seed.csv), [summary](results/stage9_mnist_colab/summary.md) | `experiments.stage9_mnist_colab` |
| **Table 16** | Alternative anchors and covariance controls | [Per-seed data](results/supplementary/table16_per_seed.csv), [summary](results/supplementary/table16_summary.csv) | `experiments.run_supplementary_simulations` |
| **MNIST smoke test** | Separate 2,000-sample pipeline check | `results/stage9_mnist_colab/smoke/per_seed.csv`, `results/stage9_mnist_colab/smoke/summary.md` | `experiments.stage9_mnist_colab` |

---

## Reproducibility & Determinism Protocol

- **Random Number Generation**: Every data generator, distributed partitioner, anchor sampler, bandwidth estimator, and K-Means initializer uses explicit `numpy.random.default_rng(seed)` / `random_state=seed` streams (`seeds = 0..9` for Stage 6 real datasets, with Stage 5a using 2026 + repetition for generation and the repetition for clustering; `seeds = 0..4` / `0..2` for Stage 5d large-scale memory profiling).
- **Hardware & Timing**: Reported wall-clock runtimes are measured on a single consumer Windows x86_64 CPU workstation (`OMP_NUM_THREADS=1`) using `time.perf_counter()`, decomposing execution into `max_worker_time` (simulated parallel local stage) + `server_time` = `parallel_wall_clock_time`. Peak memory is tracked via Python `tracemalloc`.

---

## License

Released under the [MIT License](LICENSE).
