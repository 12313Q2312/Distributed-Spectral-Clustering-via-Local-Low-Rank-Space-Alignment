# English Manuscript Numerical Synchronization Tables (Tables 3--16)

> Sources include the Stage 5a--9 archives and the [supplementary results](supplementary/README.md) for Tables 13 and 16. The legacy Stage 7 timing filenames refer to the current Table 14. All `±` values denote `mean ± sample SD` unless otherwise specified.

---

## Table 3: Controlled Synthetic 3-Cluster Benchmark (Stage 5a)

- **Setup**: $N = 180$, $d = 2$, $K = 3$, $m = 2$, $r = 3$, $a = 6$, **10 seeds** (generation `2026..2035`, clustering `0..9`), balanced split, bandwidth scale $s \in \{1.0, 0.5\}$, anchor modes `{stratified, random, missing_cluster}`.
- **Source**: `results/stage5a_summary.csv`.

| Bandwidth $s$ | Anchor Mode | Method | ARI (mean ± SD) | NMI (mean ± SD) | Cross-Node Kernel Err | Kernel Pairs | Comm Scalars | Runtime (ms) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.0` | `stratified` | Centralized SC (Upper Bound) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 32,400 | 360 | 67.91 |
| `1.0` | `stratified` | Nyström (full anchor a=6) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.007 ± 0.002 | 1,116 | 1,152 | 50.28 |
| `1.0` | `stratified` | Nyström (same rank r=3) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.022 ± 0.009 | 1,116 | 576 | 53.13 |
| `1.0` | `stratified` | DML (c=20/node) | 1.000 ± 0.000 | 1.000 ± 0.000 | — | 1,600 | 120 | 88.92 |
| `1.0` | `stratified` | LLSA (Variant B, r=3) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.014 ± 0.003 | 18,432 | 576 | 71.81 |
| `1.0` | `stratified` | LLSA (NoAlign, r=3) | 0.541 ± 0.268 | 0.619 ± 0.222 | 0.489 ± 0.306 | 18,432 | 576 | 69.94 |
| `1.0` | `random` | Centralized SC (Upper Bound) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 32,400 | 360 | 57.42 |
| `1.0` | `random` | Nyström (full anchor a=6) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.079 ± 0.109 | 1,116 | 1,152 | 54.20 |
| `1.0` | `random` | Nyström (same rank r=3) | 0.982 ± 0.044 | 0.979 ± 0.049 | 0.145 ± 0.166 | 1,116 | 576 | 60.17 |
| `1.0` | `random` | DML (c=20/node) | 1.000 ± 0.000 | 1.000 ± 0.000 | — | 1,600 | 120 | 82.31 |
| `1.0` | `random` | LLSA (Variant B, r=3) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.014 ± 0.003 | 18,432 | 576 | 57.65 |
| `1.0` | `random` | LLSA (NoAlign, r=3) | 0.491 ± 0.214 | 0.577 ± 0.177 | 0.566 ± 0.284 | 18,432 | 576 | 53.02 |
| `1.0` | `missing_cluster` | Centralized SC (Upper Bound) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 32,400 | 360 | 56.91 |
| `1.0` | `missing_cluster` | Nyström (full anchor a=6) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.146 ± 0.093 | 1,116 | 1,152 | 56.84 |
| `1.0` | `missing_cluster` | Nyström (same rank r=3) | 0.929 ± 0.130 | 0.925 ± 0.118 | 0.260 ± 0.087 | 1,116 | 576 | 57.72 |
| `1.0` | `missing_cluster` | DML (c=20/node) | 1.000 ± 0.000 | 1.000 ± 0.000 | — | 1,600 | 120 | 74.88 |
| `1.0` | `missing_cluster` | LLSA (Variant B, r=3) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.014 ± 0.003 | 18,432 | 576 | 55.35 |
| `1.0` | `missing_cluster` | LLSA (NoAlign, r=3) | 0.518 ± 0.281 | 0.599 ± 0.234 | 0.551 ± 0.312 | 18,432 | 576 | 56.34 |
| `0.5` | `stratified` | Centralized SC (Upper Bound) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 32,400 | 360 | 56.57 |
| `0.5` | `stratified` | Nyström (full anchor a=6) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.068 ± 0.022 | 1,116 | 1,152 | 54.61 |
| `0.5` | `stratified` | Nyström (same rank r=3) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.106 ± 0.038 | 1,116 | 576 | 53.30 |
| `0.5` | `stratified` | DML (c=20/node) | 1.000 ± 0.000 | 1.000 ± 0.000 | — | 1,600 | 120 | 87.18 |
| `0.5` | `stratified` | LLSA (Variant B, r=3) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.069 ± 0.016 | 18,432 | 576 | 65.75 |
| `0.5` | `stratified` | LLSA (NoAlign, r=3) | 0.535 ± 0.352 | 0.610 ± 0.299 | 1.000 ± 0.493 | 18,432 | 576 | 64.49 |
| `0.5` | `random` | Centralized SC (Upper Bound) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 32,400 | 360 | 54.03 |
| `0.5` | `random` | Nyström (full anchor a=6) | 0.981 ± 0.041 | 0.979 ± 0.041 | 0.271 ± 0.239 | 1,116 | 1,152 | 48.45 |
| `0.5` | `random` | Nyström (same rank r=3) | 0.889 ± 0.206 | 0.908 ± 0.161 | 0.298 ± 0.238 | 1,116 | 576 | 49.26 |
| `0.5` | `random` | DML (c=20/node) | 1.000 ± 0.000 | 1.000 ± 0.000 | — | 1,600 | 120 | 79.01 |
| `0.5` | `random` | LLSA (Variant B, r=3) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.069 ± 0.016 | 18,432 | 576 | 63.17 |
| `0.5` | `random` | LLSA (NoAlign, r=3) | 0.456 ± 0.324 | 0.546 ± 0.275 | 0.990 ± 0.364 | 18,432 | 576 | 59.62 |
| `0.5` | `missing_cluster` | Centralized SC (Upper Bound) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 | 32,400 | 360 | 54.37 |
| `0.5` | `missing_cluster` | Nyström (full anchor a=6) | 0.967 ± 0.071 | 0.965 ± 0.065 | 0.505 ± 0.070 | 1,116 | 1,152 | 50.32 |
| `0.5` | `missing_cluster` | Nyström (same rank r=3) | 0.791 ± 0.206 | 0.823 ± 0.151 | 0.554 ± 0.047 | 1,116 | 576 | 46.79 |
| `0.5` | `missing_cluster` | DML (c=20/node) | 1.000 ± 0.000 | 1.000 ± 0.000 | — | 1,600 | 120 | 65.82 |
| `0.5` | `missing_cluster` | LLSA (Variant B, r=3) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.069 ± 0.016 | 18,432 | 576 | 49.55 |
| `0.5` | `missing_cluster` | LLSA (NoAlign, r=3) | 0.505 ± 0.313 | 0.588 ± 0.272 | 1.038 ± 0.391 | 18,432 | 576 | 54.64 |

---

## Table 4: Propositions 3--4 Deterministic Perturbation Chain & Tightened Bounds (Stage 8 / 8b)

- **Setup**: **10 seeds** (`0..9`), $m = 2$, $a = 6$, $r = k = 3$; 3-Cluster ($N = 180, \text{std} = 1.0, s \in \{1.0, 0.5\}$) and Overlapping Gaussians ($N = 450, \text{std} = 2.5, s = 0.5$).
- **Dual-Metric Reporting**:
  1. **Measured-error metric ($\xi$)**: Proposition 4 bound $\xi = \delta / d_0 + \|W\|_2 u / d_0^2$ evaluated with measured kernel error $\delta$ and measured degree error $u$.
  2. **Propagated-bound metric ($\xi_{\mathrm{prop}}$)**: Retains measured degree error $u$ and substitutes the tightened Eq. (25) kernel bound $B_{25}^{\mathrm{tight}}$ for $\delta$, i.e., $\xi_{\mathrm{prop}} = \xi + (B_{25}^{\mathrm{tight}} - \delta)/d_0 = B_{25}^{\mathrm{tight}}/d_0 + \|W\|_2 u / d_0^2$.
- **Sources**: `results/stage8b_tier2/prop3_tight_bounds.csv`, `results/stage8_reviewer/bound_nodes.csv`.

### Table 4(a): Scenario-Level Perturbation Chain (Mean / Median across 10 Seeds)

| Scenario | Seeds | Ref. Anchor $\beta$ | Orig. $\tau_i$ | Tight $\tau_{i,XA}$ | Orig. Eq.(25) $B_{25}$ | Tight Eq.(25) $B_{25}^{\mathrm{tight}}$ | Measured $\delta$ | Measured $\xi$ | Propagated $\xi_{\mathrm{prop}}$ | Actual $\|\hat{S}-S\|_2$ | Actual $\|\sin\Theta\|_2$ | $\xi < g/2$ | $\xi_{\mathrm{prop}} < g/2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 3-Cluster (N=180, s=1.0) | 10 | 0.473 / 0.634 | 0.674 / 0.635 | 0.184 / 0.186 | 149.51 / 40.12 | 53.52 / 21.75 | 1.245 / 1.192 | 0.023 / 0.023 | 0.643 / 0.291 | 0.012 / 0.012 | 0.007 / 0.005 | 10/10 | 0/10 |
| 3-Cluster (N=180, s=0.5) | 10 | 0.616 / 0.904 | 2.238 / 2.236 | 0.625 / 0.633 | 9601.54 / 86.03 | 2317.04 / 38.63 | 3.819 / 4.005 | 0.133 / 0.127 | 48.937 / 0.900 | 0.063 / 0.065 | 0.009 / 0.008 | 10/10 | 0/10 |
| Overlapping Gaussians (N=450, s=0.5) | 10 | 0.780 / 0.821 | 14.025 / 14.298 | 2.781 / 2.707 | 1612.00 / 988.67 | 382.29 / 264.46 | 27.241 / 27.884 | 2.624 / 1.512 | 15.945 / 9.286 | 0.216 / 0.228 | 0.043 / 0.041 | 0/10 | 0/10 |

### Table 4(b): Node-Level Diagnostic Quantities in Eq. (24) (Mean / Median across 10 Seeds)

| Scenario | Node | $\tau_i$ | $e_i$ | $h_i$ | $\eta_i$ (Original) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 3-Cluster (N=180, s=1.0) | 0 | 0.669 / 0.644 | 0.0000 / 0.0000 | 0.175 / 0.186 | 0.000 / 0.000 |
| 3-Cluster (N=180, s=1.0) | 1 | 0.674 / 0.635 | 0.0092 / 0.0065 | 0.190 / 0.199 | 4.942 / 1.702 |
| 3-Cluster (N=180, s=0.5) | 0 | 2.026 / 2.129 | 0.0000 / 0.0000 | 0.576 / 0.578 | 0.000 / 0.000 |
| 3-Cluster (N=180, s=0.5) | 1 | 2.238 / 2.236 | 0.0329 / 0.0283 | 0.654 / 0.656 | 49.842 / 3.999 |
| Overlapping Gaussians (N=450, s=0.5) | 0 | 14.121 / 14.721 | 0.0000 / 0.0000 | 2.771 / 2.740 | 0.000 / 0.000 |
| Overlapping Gaussians (N=450, s=0.5) | 1 | 14.025 / 14.298 | 0.0715 / 0.0691 | 2.877 / 2.816 | 26.500 / 21.131 |

---

## Table 5: Hard Manifolds, Matrix-Free Clipping Equivalence & Narrow-Kernel Cliff (Stage 5b / 8b)

- **Setup**: 10 seeds (`0..9`) for Overlapping Gaussians ($N=450, m=2, K=3, r=3, a=6$), Two Moons ($N=500, m=2, K=2, r=12, a=24, s=0.15$), Concentric Circles ($N=500, m=2, K=2, r=12, a=24, s=0.15$), and Label Skew ($N=450, K=3, m \in \{2, 3\}, \alpha=0.3$).
- **Sources**: `results/stage5b_summary.csv`, `results/stage5b_boundary_diag.csv`, `results/stage8b_tier2/matrix_free_clipped_verification.csv`.

### Table 5(a): Hard Geometry & Label-Skew Benchmarks (10 Seeds)

| Scenario | Method | ARI (mean ± SD) | NMI (mean ± SD) | Cross-Node Kernel Err | Comm Scalars |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Overlapping Gaussians — random | Centralized SC (Upper Bound) | 0.890 ± 0.041 | 0.854 ± 0.046 | 0.000 | 900 |
| Overlapping Gaussians — random | Nyström (full anchor a=6) | 0.859 ± 0.059 | 0.825 ± 0.058 | 0.282 | 2,772 |
| Overlapping Gaussians — random | Nyström (same rank r=3) | 0.824 ± 0.083 | 0.795 ± 0.078 | 0.386 | 1,386 |
| Overlapping Gaussians — random | DML (c=20/node) | 0.855 ± 0.058 | 0.822 ± 0.059 | — | 120 |
| Overlapping Gaussians — random | LLSA (Variant B, r=3) | 0.886 ± 0.040 | 0.848 ± 0.044 | 0.226 | 1,386 |
| Overlapping Gaussians — random | LLSA (NoAlign, r=3) | 0.294 ± 0.155 | 0.351 ± 0.135 | 1.324 | 1,386 |
| Overlapping Gaussians — missing-cluster | Centralized SC (Upper Bound) | 0.890 ± 0.041 | 0.854 ± 0.046 | 0.000 | 900 |
| Overlapping Gaussians — missing-cluster | Nyström (full anchor a=6) | 0.762 ± 0.093 | 0.751 ± 0.072 | 0.419 | 2,772 |
| Overlapping Gaussians — missing-cluster | Nyström (same rank r=3) | 0.486 ± 0.114 | 0.546 ± 0.087 | 0.523 | 1,386 |
| Overlapping Gaussians — missing-cluster | DML (c=20/node) | 0.855 ± 0.058 | 0.822 ± 0.059 | — | 120 |
| Overlapping Gaussians — missing-cluster | LLSA (Variant B, r=3) | 0.887 ± 0.039 | 0.849 ± 0.043 | 0.226 | 1,386 |
| Overlapping Gaussians — missing-cluster | LLSA (NoAlign, r=3) | 0.382 ± 0.223 | 0.430 ± 0.189 | 1.064 | 1,386 |
| Two Moons (s=0.15) — random | Centralized SC (Upper Bound) | 0.968 ± 0.031 | 0.940 ± 0.053 | 0.000 | 1,000 |
| Two Moons (s=0.15) — random | Nyström (full anchor a=24) | 0.634 ± 0.335 | 0.618 ± 0.277 | 0.452 | 13,152 |
| Two Moons (s=0.15) — random | Nyström (same rank r=12) | 0.609 ± 0.356 | 0.603 ± 0.301 | 0.550 | 6,576 |
| Two Moons (s=0.15) — random | Nyström (same rank r=12, clipped) | 0.650 ± 0.350 | 0.635 ± 0.280 | 0.550 | 6,576 |
| Two Moons (s=0.15) — random | DML (c=16/node) | 0.998 ± 0.005 | 0.997 ± 0.011 | — | 96 |
| Two Moons (s=0.15) — random | LLSA (Variant B, r=12) | 0.326 ± 0.319 | 0.365 ± 0.291 | 0.490 | 6,576 |
| Two Moons (s=0.15) — random | LLSA (Variant A Clipped, r=12) | 0.989 ± 0.013 | 0.976 ± 0.026 | 0.490 | 6,576 |
| Two Moons (s=0.15) — random | LLSA (NoAlign, r=12) | 0.030 ± 0.020 | 0.024 ± 0.015 | 1.427 | 6,576 |
| Two Moons (s=0.15) — missing-cluster | Centralized SC (Upper Bound) | 0.968 ± 0.031 | 0.940 ± 0.053 | 0.000 | 1,000 |
| Two Moons (s=0.15) — missing-cluster | Nyström (full anchor a=24) | 0.212 ± 0.179 | 0.211 ± 0.159 | 0.724 | 13,152 |
| Two Moons (s=0.15) — missing-cluster | Nyström (same rank r=12) | 0.228 ± 0.040 | 0.226 ± 0.029 | 0.740 | 6,576 |
| Two Moons (s=0.15) — missing-cluster | Nyström (same rank r=12, clipped) | 0.220 ± 0.043 | 0.221 ± 0.022 | 0.740 | 6,576 |
| Two Moons (s=0.15) — missing-cluster | DML (c=16/node) | 0.998 ± 0.005 | 0.997 ± 0.011 | — | 96 |
| Two Moons (s=0.15) — missing-cluster | LLSA (Variant B, r=12) | 0.076 ± 0.098 | 0.059 ± 0.075 | 0.774 | 6,576 |
| Two Moons (s=0.15) — missing-cluster | LLSA (Variant A Clipped, r=12) | 0.967 ± 0.046 | 0.946 ± 0.066 | 0.774 | 6,576 |
| Two Moons (s=0.15) — missing-cluster | LLSA (NoAlign, r=12) | 0.072 ± 0.135 | 0.056 ± 0.106 | 1.394 | 6,576 |
| Concentric Circles (s=0.15) — random | Centralized SC (Upper Bound) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 | 1,000 |
| Concentric Circles (s=0.15) — random | Nyström (full anchor a=24) | 0.208 ± 0.158 | 0.278 ± 0.124 | 0.566 | 13,152 |
| Concentric Circles (s=0.15) — random | Nyström (same rank r=12) | 0.163 ± 0.237 | 0.213 ± 0.222 | 0.675 | 6,576 |
| Concentric Circles (s=0.15) — random | Nyström (same rank r=12, clipped) | 0.260 ± 0.230 | 0.308 ± 0.180 | 0.675 | 6,576 |
| Concentric Circles (s=0.15) — random | DML (c=16/node) | 0.556 ± 0.411 | 0.606 ± 0.358 | — | 96 |
| Concentric Circles (s=0.15) — random | LLSA (Variant B, r=12) | 0.045 ± 0.084 | 0.063 ± 0.111 | 0.739 | 6,576 |
| Concentric Circles (s=0.15) — random | LLSA (Variant A Clipped, r=12) | 0.845 ± 0.292 | 0.852 ± 0.257 | 0.739 | 6,576 |
| Concentric Circles (s=0.15) — random | LLSA (NoAlign, r=12) | 0.026 ± 0.053 | 0.021 ± 0.041 | 1.334 | 6,576 |
| Concentric Circles (s=0.15) — missing-cluster | Centralized SC (Upper Bound) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.000 | 1,000 |
| Concentric Circles (s=0.15) — missing-cluster | Nyström (full anchor a=24) | 0.003 ± 0.011 | 0.004 ± 0.008 | 0.577 | 13,152 |
| Concentric Circles (s=0.15) — missing-cluster | Nyström (same rank r=12) | -0.001 ± 0.000 | 0.000 ± 0.000 | 0.600 | 6,576 |
| Concentric Circles (s=0.15) — missing-cluster | Nyström (same rank r=12, clipped) | -0.001 ± 0.001 | 0.001 ± 0.001 | 0.600 | 6,576 |
| Concentric Circles (s=0.15) — missing-cluster | DML (c=16/node) | 0.556 ± 0.411 | 0.606 ± 0.358 | — | 96 |
| Concentric Circles (s=0.15) — missing-cluster | LLSA (Variant B, r=12) | 0.034 ± 0.051 | 0.026 ± 0.038 | 0.733 | 6,576 |
| Concentric Circles (s=0.15) — missing-cluster | LLSA (Variant A Clipped, r=12) | 0.922 ± 0.147 | 0.906 ± 0.162 | 0.733 | 6,576 |
| Concentric Circles (s=0.15) — missing-cluster | LLSA (NoAlign, r=12) | 0.020 ± 0.045 | 0.017 ± 0.035 | 1.385 | 6,576 |
| Label Skew (m=2, alpha=0.3) | Centralized SC (Upper Bound) | 0.995 ± 0.005 | 0.992 ± 0.009 | 0.000 | 900 |
| Label Skew (m=2, alpha=0.3) | Nyström (full anchor a=10) | 0.994 ± 0.006 | 0.990 ± 0.009 | 0.132 | 4,700 |
| Label Skew (m=2, alpha=0.3) | Nyström (same rank r=3) | 0.994 ± 0.005 | 0.990 ± 0.008 | 0.249 | 1,410 |
| Label Skew (m=2, alpha=0.3) | Nyström (same rank r=5) | 0.994 ± 0.005 | 0.990 ± 0.008 | 0.198 | 2,350 |
| Label Skew (m=2, alpha=0.3) | DML (c=20/node) | 0.995 ± 0.005 | 0.992 ± 0.010 | — | 120 |
| Label Skew (m=2, alpha=0.3) | LLSA (Aligned, r=k=3) | 0.761 ± 0.340 | 0.766 ± 0.322 | 0.887 | 1,410 |
| Label Skew (m=2, alpha=0.3) | LLSA (Aligned, r=k+2=5) | 0.972 ± 0.035 | 0.964 ± 0.041 | 0.628 | 2,350 |
| Label Skew (m=3, alpha=0.3) | Centralized SC (Upper Bound) | 0.995 ± 0.005 | 0.992 ± 0.009 | 0.000 | 900 |
| Label Skew (m=3, alpha=0.3) | Nyström (full anchor a=10) | 0.967 ± 0.094 | 0.969 ± 0.080 | 0.142 | 4,800 |
| Label Skew (m=3, alpha=0.3) | Nyström (same rank r=3) | 0.933 ± 0.176 | 0.947 ± 0.118 | 0.273 | 1,440 |
| Label Skew (m=3, alpha=0.3) | Nyström (same rank r=5) | 0.964 ± 0.095 | 0.964 ± 0.082 | 0.216 | 2,400 |
| Label Skew (m=3, alpha=0.3) | DML (c=20/node) | 0.994 ± 0.007 | 0.990 ± 0.012 | — | 179 |
| Label Skew (m=3, alpha=0.3) | LLSA (Aligned, r=k=3) | 0.686 ± 0.333 | 0.688 ± 0.318 | 0.700 | 1,440 |
| Label Skew (m=3, alpha=0.3) | LLSA (Aligned, r=k+2=5) | 0.744 ± 0.336 | 0.773 ± 0.309 | 0.423 | 2,400 |

### Table 5(b): Narrow-Kernel Sign-Flip Cliff & Axis Singular-Value Ratio $\rho_{\mathrm{axis}} = \gamma_r/\gamma_1$ (Missing-Cluster, 10 Seeds)

| Bandwidth Scale $s$ | LLSA ($r=3$) ARI | Nyström ($r=3$) ARI | Mean $\rho_{\mathrm{axis}}$ | Sign-Flip Count (ARI < 0.95) |
| :---: | :---: | :---: | :---: | :---: |
| `0.50` | 1.000 ± 0.000 | 0.791 ± 0.206 | `3.25e-03` | 0/10 |
| `0.30` | 1.000 ± 0.000 | 0.618 ± 0.160 | `2.77e-04` | 0/10 |
| `0.20` | 1.000 ± 0.000 | 0.577 ± 0.130 | `2.86e-06` | 0/10 |
| `0.12` | 0.869 ± 0.170 | 0.576 ± 0.130 | `2.97e-11` | 4/10 |

### Table 5(c): Matrix-Free Chunked `LinearOperator` Clipped Solver Verification (`solve_clipped_matrix_free`, $B=256$)

| Benchmark Case | $N$ | $r / k$ | Explicit Ver. A Peak RAM (MB) | Matrix-Free Peak RAM (MB) | RAM Reduction | Max Eig Diff | Subspace Diff | Explicit / Matrix-Free ARI | Explicit / Matrix-Free Time (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Synthetic_N5000_s0.25` | 5,000 | 3 / 3 | 574.16 | **12.80** | **44.9x** | `2.22e-16` | `5.95e-16` | 0.8884 / 0.8884 | 742.8 / 2257.7 |
| `USPS_N9278_shift_s0.5` | 9,278 | 10 / 10 | 1974.50 | **25.86** | **76.4x** | `4.44e-16` | `1.83e-15` | 0.3607 / 0.3607 | 3109.9 / 10749.4 |

> Across all **40/40** non-convex manifold equivalence runs (Two Moons + Concentric Circles): `max eig diff = 7.772e-16`, `max subspace diff = 2.417e-14`, `max degree diff = 0.000e+00`, exact ARI match = `40/40`.

---

## Table 6: Multi-Node & Large-Sample Scalability (Stages 5c & 5d)

- **Sources**: `results/stage5c_summary.csv` ($N=900, K=3, a=10$, 10 seeds), `results/stage5d_summary.csv` ($N \in \{2000, 5000, 10000\}, m \in \{5, 10\}, K=3, r=3, a=10$, 5 repeats for $N=2000$ and 3 repeats for $N=5000, 10000$).

### Table 6(a): Multi-Node Scaling (Stage 5c, Balanced Split, Random Anchors, $N=900$, 10 Seeds)

| Nodes $m$ | Method | ARI (mean ± SD) | NMI (mean ± SD) | Max Per-Node Kernel Pairs | Total Kernel Pairs | Comm Scalars |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 2 | Centralized SC (Upper Bound) | 0.896 ± 0.053 | 0.858 ± 0.058 | 810,000 | 810,000 | 1,800 |
| 2 | Nyström (full anchor a=10) | 0.880 ± 0.062 | 0.845 ± 0.065 | 4,500 | 9,100 | 9,200 |
| 2 | Nyström (same rank r=3) | 0.793 ± 0.186 | 0.773 ± 0.158 | 4,500 | 9,100 | 2,760 |
| 2 | Nyström (same rank r=5) | 0.866 ± 0.081 | 0.831 ± 0.084 | 4,500 | 9,100 | 4,600 |
| 2 | DML (c=20/node) | 0.874 ± 0.053 | 0.838 ± 0.057 | 1,600 | 1,600 | 120 |
| 2 | LLSA (Aligned, r=3) | 0.894 ± 0.052 | 0.856 ± 0.058 | 211,600 | 423,200 | 2,760 |
| 2 | LLSA (Aligned, r=5) | 0.894 ± 0.052 | 0.856 ± 0.057 | 211,600 | 423,200 | 4,600 |
| 2 | LLSA (NoAlign, r=3) | 0.504 ± 0.288 | 0.527 ± 0.249 | 211,600 | 423,200 | 2,760 |
| 5 | Centralized SC (Upper Bound) | 0.896 ± 0.053 | 0.858 ± 0.058 | 810,000 | 810,000 | 1,800 |
| 5 | Nyström (full anchor a=10) | 0.879 ± 0.063 | 0.844 ± 0.066 | 1,800 | 9,100 | 9,500 |
| 5 | Nyström (same rank r=3) | 0.793 ± 0.187 | 0.773 ± 0.159 | 1,800 | 9,100 | 2,850 |
| 5 | Nyström (same rank r=5) | 0.867 ± 0.081 | 0.831 ± 0.083 | 1,800 | 9,100 | 4,750 |
| 5 | DML (c=20/node) | 0.873 ± 0.058 | 0.835 ± 0.062 | 10,000 | 10,000 | 300 |
| 5 | LLSA (Aligned, r=3) | 0.894 ± 0.054 | 0.855 ± 0.061 | 36,100 | 180,500 | 2,850 |
| 5 | LLSA (Aligned, r=5) | 0.834 ± 0.189 | 0.798 ± 0.187 | 36,100 | 180,500 | 4,750 |
| 5 | LLSA (NoAlign, r=3) | 0.237 ± 0.114 | 0.256 ± 0.117 | 36,100 | 180,500 | 2,850 |
| 10 | Centralized SC (Upper Bound) | 0.896 ± 0.053 | 0.858 ± 0.058 | 810,000 | 810,000 | 1,800 |
| 10 | Nyström (full anchor a=10) | 0.879 ± 0.063 | 0.844 ± 0.066 | 900 | 9,100 | 10,000 |
| 10 | Nyström (same rank r=3) | 0.792 ± 0.187 | 0.773 ± 0.158 | 900 | 9,100 | 3,000 |
| 10 | Nyström (same rank r=5) | 0.867 ± 0.081 | 0.831 ± 0.083 | 900 | 9,100 | 5,000 |
| 10 | DML (c=20/node) | 0.877 ± 0.057 | 0.838 ± 0.059 | 40,000 | 40,000 | 600 |
| 10 | LLSA (Aligned, r=3) | 0.890 ± 0.053 | 0.851 ± 0.059 | 10,000 | 100,000 | 3,000 |
| 10 | LLSA (Aligned, r=5) | 0.827 ± 0.220 | 0.793 ± 0.211 | 10,000 | 100,000 | 5,000 |
| 10 | LLSA (NoAlign, r=3) | 0.088 ± 0.053 | 0.091 ± 0.053 | 10,000 | 100,000 | 3,000 |

### Table 6(b): Large-Scale Benchmark at $N = 10,000, m = 10$ (Stage 5d, 3 Repeats)

| Anchor Mode | Method | ARI (mean ± SD) | NMI (mean ± SD) | Max Worker (ms) | Server (ms) | Parallel Time (ms) | Serial Time (ms) | Peak RAM (MB) | Theo. Matrix (MB) | Max Node Pairs | Comm Scalars |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `random` | Centralized SC (Upper Bound) | 0.895 ± 0.061 | 0.850 ± 0.064 | 0.0 | 2333.2 | **2333.2** | 2333.2 | **2400.16** | 800.00 | 100,000,000 | 20,000 |
| `random` | LLSA (Variant A Explicit, r=3) | 0.895 ± 0.058 | 0.850 ± 0.063 | 20.8 | 1888.8 | **1909.6** | 2081.4 | **1604.75** | 800.00 | 1,020,100 | 30,300 |
| `random` | LLSA (Variant B Dual, r=3) | 0.895 ± 0.058 | 0.850 ± 0.063 | 22.5 | 47.4 | **69.8** | 235.2 | **24.73** | 8.16 | 1,020,100 | 30,300 |
| `random` | Nyström (full anchor a=10) | 0.892 ± 0.061 | 0.846 ± 0.064 | 0.1 | 47.1 | **47.4** | 48.1 | **3.56** | 0.80 | 10,000 | 101,000 |
| `random` | Nyström (same rank r=3) | 0.869 ± 0.051 | 0.825 ± 0.050 | 0.2 | 47.6 | **48.1** | 48.8 | **2.43** | 0.24 | 10,000 | 30,300 |
| `random` | DML (250 pts total) | 0.859 ± 0.072 | 0.809 ± 0.067 | 25.0 | 19.8 | **44.8** | 211.8 | **2.08** | 0.50 | 62,500 | 750 |
| `missing_cluster` | Centralized SC (Upper Bound) | 0.895 ± 0.061 | 0.850 ± 0.064 | 0.0 | 2333.2 | **2333.2** | 2333.2 | **2400.16** | 800.00 | 100,000,000 | 20,000 |
| `missing_cluster` | LLSA (Variant A Explicit, r=3) | 0.896 ± 0.059 | 0.851 ± 0.063 | 22.7 | 2020.1 | **2042.8** | 2213.9 | **1604.75** | 800.00 | 1,020,100 | 30,300 |
| `missing_cluster` | LLSA (Variant B Dual, r=3) | 0.896 ± 0.059 | 0.851 ± 0.063 | 21.3 | 50.1 | **71.4** | 236.4 | **24.73** | 8.16 | 1,020,100 | 30,300 |
| `missing_cluster` | Nyström (full anchor a=10) | 0.733 ± 0.182 | 0.722 ± 0.149 | 0.1 | 55.8 | **56.1** | 56.8 | **3.56** | 0.80 | 10,000 | 101,000 |
| `missing_cluster` | Nyström (same rank r=3) | 0.355 ± 0.091 | 0.421 ± 0.107 | 0.1 | 72.5 | **72.9** | 73.6 | **2.43** | 0.24 | 10,000 | 30,300 |
| `missing_cluster` | DML (250 pts total) | 0.859 ± 0.072 | 0.809 ± 0.067 | 25.0 | 19.8 | **44.8** | 211.8 | **2.08** | 0.50 | 62,500 | 750 |

### Table 6(c): Sample-Size Scaling at $m = 5$, Random Anchors ($N = 2,000 / 5,000 / 10,000$)

| $N$ | Repeats | Method | ARI (mean ± SD) | NMI (mean ± SD) | Parallel Time (ms) | Peak RAM (MB) | Max Node Pairs | Comm Scalars |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `2,000` | 5 | Centralized SC (Upper Bound) | 0.889 ± 0.062 | 0.848 ± 0.066 | 1211.9 | 128.07 | 4,000,000 | 4,000 |
| `2,000` | 5 | LLSA (Variant A Explicit, r=3) | 0.889 ± 0.061 | 0.846 ± 0.066 | 1198.3 | 128.21 | 168,100 | 6,150 |
| `2,000` | 5 | LLSA (Variant B Dual, r=3) | 0.889 ± 0.061 | 0.846 ± 0.066 | 38.0 | 4.09 | 168,100 | 6,150 |
| `2,000` | 5 | Nyström (full anchor a=10) | 0.883 ± 0.060 | 0.842 ± 0.062 | 25.4 | 0.76 | 4,000 | 20,500 |
| `2,000` | 5 | Nyström (same rank r=3) | 0.856 ± 0.077 | 0.816 ± 0.077 | 24.4 | 0.53 | 4,000 | 6,150 |
| `2,000` | 5 | DML (50 pts total) | 0.846 ± 0.064 | 0.799 ± 0.061 | 25.4 | 0.12 | 2,500 | 150 |
| `5,000` | 3 | Centralized SC (Upper Bound) | 0.894 ± 0.066 | 0.850 ± 0.068 | 628.6 | 600.08 | 25,000,000 | 10,000 |
| `5,000` | 3 | LLSA (Variant A Explicit, r=3) | 0.891 ± 0.063 | 0.846 ± 0.066 | 495.9 | 402.38 | 1,020,100 | 15,150 |
| `5,000` | 3 | LLSA (Variant B Dual, r=3) | 0.891 ± 0.063 | 0.846 ± 0.066 | 51.8 | 24.60 | 1,020,100 | 15,150 |
| `5,000` | 3 | Nyström (full anchor a=10) | 0.863 ± 0.072 | 0.823 ± 0.075 | 39.3 | 1.83 | 10,000 | 50,500 |
| `5,000` | 3 | Nyström (same rank r=3) | 0.730 ± 0.252 | 0.722 ± 0.201 | 39.4 | 1.27 | 10,000 | 15,150 |
| `5,000` | 3 | DML (125 pts total) | 0.860 ± 0.074 | 0.810 ± 0.074 | 46.1 | 0.55 | 15,625 | 375 |
| `10,000` | 3 | Centralized SC (Upper Bound) | 0.895 ± 0.061 | 0.850 ± 0.064 | 2473.7 | 2400.16 | 100,000,000 | 20,000 |
| `10,000` | 3 | LLSA (Variant A Explicit, r=3) | 0.896 ± 0.059 | 0.851 ± 0.063 | 1952.7 | 1604.74 | 4,040,100 | 30,150 |
| `10,000` | 3 | LLSA (Variant B Dual, r=3) | 0.896 ± 0.059 | 0.851 ± 0.063 | 126.5 | 97.19 | 4,040,100 | 30,150 |
| `10,000` | 3 | Nyström (full anchor a=10) | 0.892 ± 0.061 | 0.846 ± 0.064 | 50.1 | 3.63 | 20,000 | 100,500 |
| `10,000` | 3 | Nyström (same rank r=3) | 0.869 ± 0.051 | 0.825 ± 0.050 | 48.6 | 2.51 | 20,000 | 30,150 |
| `10,000` | 3 | DML (250 pts total) | 0.872 ± 0.068 | 0.826 ± 0.065 | 62.5 | 2.08 | 62,500 | 750 |

---

## Table 7: Local Rank Sensitivity & High-Dimensional Spectral Denoising (Stage 5e)

- **Sources**: `results/stage5e_sub2_rank.csv`, `results/stage5e_sub4_highdim.csv`, `results/stage5e_sub1_anchors.csv` (10 seeds each).

### Table 7(a): Local Truncation Rank $r \in \{3, 4, 5, 6, 8\}$ Sensitivity ($a = 20$, 10 Seeds)

| Regime | Rank $r$ | LLSA ARI (mean ± SD) | Nyström ($r$) ARI (mean ± SD) | LLSA Cross Err | Nyström Cross Err | PF Alarm Count | Comm Scalars |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `balanced_missing_cluster` | 3 | 0.896 ± 0.051 | 0.576 ± 0.158 | 0.225 | 0.507 | 0/10 | 3,000 |
| `balanced_missing_cluster` | 4 | 0.854 ± 0.069 | 0.702 ± 0.124 | 0.257 | 0.463 | 0/10 | 4,000 |
| `balanced_missing_cluster` | 5 | 0.895 ± 0.049 | 0.779 ± 0.059 | 0.164 | 0.419 | 0/10 | 5,000 |
| `balanced_missing_cluster` | 6 | 0.894 ± 0.052 | 0.795 ± 0.053 | 0.122 | 0.405 | 0/10 | 6,000 |
| `balanced_missing_cluster` | 8 | 0.895 ± 0.053 | 0.829 ± 0.044 | 0.069 | 0.370 | 0/10 | 8,000 |
| `label_skew_random` | 3 | 0.417 ± 0.281 | 0.932 ± 0.113 | 0.886 | 0.338 | 8/10 | 3,000 |
| `label_skew_random` | 4 | 0.591 ± 0.327 | 0.976 ± 0.017 | 0.768 | 0.294 | 8/10 | 4,000 |
| `label_skew_random` | 5 | 0.685 ± 0.328 | 0.975 ± 0.019 | 0.599 | 0.270 | 8/10 | 5,000 |
| `label_skew_random` | 6 | 0.730 ± 0.383 | 0.975 ± 0.019 | 0.552 | 0.241 | 5/10 | 6,000 |
| `label_skew_random` | 8 | 0.809 ± 0.324 | 0.976 ± 0.017 | 0.365 | 0.189 | 3/10 | 8,000 |

### Table 7(b): High-Dimensional Spectral Denoising ($N=1,000, m=5, K=3, r=3, a=10$, 10 Seeds)

| Dimension $d$ | Anchor Mode | Method | ARI (mean ± SD) | NMI (mean ± SD) | Cross Err | Comm Scalars | Comm vs. Centralized (%) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 50 | `random` | Centralized SC (Upper Bound) | 0.903 ± 0.028 | 0.851 ± 0.034 | 0.000 | 50,000 | 100.00% |
| 50 | `random` | LLSA (Variant B, r=3) | 0.881 ± 0.035 | 0.824 ± 0.039 | 0.241 | 3,150 | 6.30% |
| 50 | `random` | Nyström (full anchor a=10) | 0.552 ± 0.135 | 0.493 ± 0.113 | 0.438 | 10,500 | 21.00% |
| 50 | `random` | Nyström (same rank r=3) | 0.402 ± 0.130 | 0.358 ± 0.105 | 0.455 | 3,150 | 6.30% |
| 50 | `random` | DML (100 pts total) | 0.650 ± 0.065 | 0.577 ± 0.063 | — | 5,100 | 10.20% |
| 50 | `missing_cluster` | Centralized SC (Upper Bound) | 0.903 ± 0.028 | 0.851 ± 0.034 | 0.000 | 50,000 | 100.00% |
| 50 | `missing_cluster` | LLSA (Variant B, r=3) | 0.877 ± 0.031 | 0.819 ± 0.037 | 0.241 | 3,150 | 6.30% |
| 50 | `missing_cluster` | Nyström (full anchor a=10) | 0.380 ± 0.082 | 0.348 ± 0.065 | 0.460 | 10,500 | 21.00% |
| 50 | `missing_cluster` | Nyström (same rank r=3) | 0.247 ± 0.045 | 0.242 ± 0.040 | 0.476 | 3,150 | 6.30% |
| 50 | `missing_cluster` | DML (100 pts total) | 0.650 ± 0.065 | 0.577 ± 0.063 | — | 5,100 | 10.20% |
| 100 | `random` | Centralized SC (Upper Bound) | 0.897 ± 0.033 | 0.843 ± 0.041 | 0.000 | 100,000 | 100.00% |
| 100 | `random` | LLSA (Variant B, r=3) | 0.863 ± 0.037 | 0.801 ± 0.043 | 0.192 | 3,150 | 3.15% |
| 100 | `random` | Nyström (full anchor a=10) | 0.333 ± 0.099 | 0.290 ± 0.086 | 0.427 | 10,500 | 10.50% |
| 100 | `random` | Nyström (same rank r=3) | 0.213 ± 0.090 | 0.192 ± 0.074 | 0.434 | 3,150 | 3.15% |
| 100 | `random` | DML (100 pts total) | 0.442 ± 0.045 | 0.389 ± 0.041 | — | 10,100 | 10.10% |
| 100 | `missing_cluster` | Centralized SC (Upper Bound) | 0.897 ± 0.033 | 0.843 ± 0.041 | 0.000 | 100,000 | 100.00% |
| 100 | `missing_cluster` | LLSA (Variant B, r=3) | 0.858 ± 0.041 | 0.796 ± 0.048 | 0.191 | 3,150 | 3.15% |
| 100 | `missing_cluster` | Nyström (full anchor a=10) | 0.216 ± 0.042 | 0.204 ± 0.041 | 0.438 | 10,500 | 10.50% |
| 100 | `missing_cluster` | Nyström (same rank r=3) | 0.152 ± 0.072 | 0.147 ± 0.068 | 0.445 | 3,150 | 3.15% |
| 100 | `missing_cluster` | DML (100 pts total) | 0.442 ± 0.045 | 0.389 ± 0.041 | — | 10,100 | 10.10% |

### Table 7(c): Anchor Budget Sensitivity ($a \in \{3, 4, 6, 10, 20, 40\}$, $K=3, r=3$, 10 Seeds)

| Anchor Mode | $a$ | LLSA ($r=3$) ARI | Nyström (full $a$) ARI | Nyström ($r=3$) ARI | LLSA Cross Err | Mean $\rho_{\mathrm{plane}}$ | Mean $\rho_{\mathrm{axis}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `random` | 3 | 0.895 ± 0.052 | 0.537 ± 0.132 | 0.537 ± 0.132 | 0.234 | 0.275 | 0.006 |
| `random` | 4 | 0.895 ± 0.051 | 0.761 ± 0.137 | 0.757 ± 0.143 | 0.227 | 0.470 | 0.146 |
| `random` | 6 | 0.896 ± 0.051 | 0.821 ± 0.156 | 0.754 ± 0.177 | 0.226 | 0.501 | 0.167 |
| `random` | 10 | 0.894 ± 0.052 | 0.866 ± 0.066 | 0.776 ± 0.160 | 0.226 | 0.468 | 0.201 |
| `random` | 20 | 0.895 ± 0.052 | 0.895 ± 0.054 | 0.874 ± 0.058 | 0.225 | 0.636 | 0.339 |
| `random` | 40 | 0.894 ± 0.053 | 0.896 ± 0.053 | 0.898 ± 0.045 | 0.224 | 0.664 | 0.387 |
| `missing_cluster` | 3 | 0.895 ± 0.052 | 0.573 ± 0.160 | 0.573 ± 0.160 | 0.228 | 0.312 | 0.020 |
| `missing_cluster` | 4 | 0.895 ± 0.055 | 0.549 ± 0.122 | 0.463 ± 0.138 | 0.227 | 0.454 | 0.011 |
| `missing_cluster` | 6 | 0.896 ± 0.052 | 0.847 ± 0.048 | 0.605 ± 0.194 | 0.227 | 0.451 | 0.036 |
| `missing_cluster` | 10 | 0.896 ± 0.054 | 0.803 ± 0.133 | 0.616 ± 0.170 | 0.226 | 0.460 | 0.031 |
| `missing_cluster` | 20 | 0.895 ± 0.052 | 0.871 ± 0.063 | 0.615 ± 0.155 | 0.225 | 0.599 | 0.040 |
| `missing_cluster` | 40 | 0.896 ± 0.052 | 0.894 ± 0.051 | 0.568 ± 0.146 | 0.225 | 0.624 | 0.047 |

---

## Table 8: Main Public Dataset Comparison (Stages 6 & 7)

- **Setup**: `random` partition, $s = 1.0$, $m = 5$, $r = k$, $a = 2k$, **10 seeds** (`0..9`). Anchors are held out prior to partitioning ($N = N_0 - 2k$, strict zero overlap).
- **Key Verification (USPS, $N=9,278, d=256, k=10$)**: LLSA (Variant B, $r=10$) achieves **ACC = `0.700 ± 0.003`** (`0.700453` exact) vs. Centralized **`0.702 ± 0.000`** (`0.701692`), and **ARI = `0.588 ± 0.003`** (`0.587590`) vs. Centralized **`0.591 ± 0.001`** (`0.590866`), using only **3.95%** of centralized raw-feature upload scalars (`93,780` vs. `2,375,168`).
- **Deterministic `eigsh` ($v_0 = \mathbf{1}$) Note on USPS NoAlign**: On Wine, Breast Cancer, and Digits ($n_i + a \le 1000$), local eigendecomposition uses deterministic `eigh`, so Stage 6 and Stage 7 match to `< 1e-12`. On USPS ($n_i + a \approx 1876 > 1000$), `eigsh` with fixed $v_0 = \mathbf{1}$ (Stage 7) yields `NoAlign` ACC = `0.618 ± 0.034`, ARI = `0.455 ± 0.049`, NMI = `0.530 ± 0.043` (whereas Stage 6 random-$v_0$ `eigsh` yielded `0.332 ± 0.034` / `0.146 ± 0.036` / `0.239 ± 0.043`; LLSA aligned is completely invariant to $v_0$: `0.700` ACC, `0.588` ARI in both).
- **Sources**: `results/stage6_real_datasets_refined.csv`, `results/stage7_rebuttal/stage7_same_factor_main_40seeds.csv`.

| Dataset ($N, d, k$) | Method | ACC (mean ± SD) | ARI (mean ± SD) | NMI (mean ± SD) | Main Upload | Init Upload | Upload vs. Cent. | $\lambda_{\max}(G)$ | $\rho_{\mathrm{plane}}$ | Max Worker (ms) | Parallel Time (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Wine** ($N=172, d=13, k=3$) | Centralized SC (Upper Bound) | 0.974 ± 0.004 | 0.918 ± 0.013 | 0.894 ± 0.017 | 2,236 | 0 | 100.00% | — | — | 0.0 | 10.9 |
| **Wine** ($N=172, d=13, k=3$) | LLSA (Variant B, r=3) | 0.962 ± 0.010 | 0.885 ± 0.029 | 0.859 ± 0.032 | 606 | 145 | 27.10% | 1.0000 | 0.198 | 0.4 | 9.1 |
| **Wine** ($N=172, d=13, k=3$) | LLSA (NoAlign, r=3) | 0.795 ± 0.063 | 0.502 ± 0.113 | 0.515 ± 0.091 | 606 | 145 | 27.10% | 1.0000 | — | 0.3 | 9.3 |
| **Wine** ($N=172, d=13, k=3$) | Nyström (same rank r=3) | 0.794 ± 0.111 | 0.532 ± 0.176 | 0.565 ± 0.136 | 516 | 145 | 23.08% | — | — | 0.0 | 9.3 |
| **Wine** ($N=172, d=13, k=3$) | Nyström (full anchor a=6) | 0.897 ± 0.065 | 0.721 ± 0.146 | 0.715 ± 0.127 | 1,032 | 145 | 46.15% | — | — | 0.0 | 8.0 |
| **Wine** ($N=172, d=13, k=3$) | DML (c=20/node) | 0.962 ± 0.015 | 0.884 ± 0.042 | 0.858 ± 0.044 | 1,300 | 145 | 58.14% | — | — | 5.1 | 14.2 |
| **Breast Cancer** ($N=565, d=30, k=2$) | Centralized SC (Upper Bound) | 0.923 ± 0.001 | 0.713 ± 0.003 | 0.592 ± 0.003 | 16,950 | 0 | 100.00% | — | — | 0.0 | 50.2 |
| **Breast Cancer** ($N=565, d=30, k=2$) | LLSA (Variant B, r=2) | 0.924 ± 0.005 | 0.716 ± 0.016 | 0.596 ± 0.017 | 1,170 | 315 | 6.90% | 1.0000 | 1.000 | 1.2 | 9.2 |
| **Breast Cancer** ($N=565, d=30, k=2$) | LLSA (NoAlign, r=2) | 0.639 ± 0.085 | 0.096 ± 0.121 | 0.067 ± 0.088 | 1,170 | 315 | 6.90% | 3.60e+13 | — | 1.3 | 9.7 |
| **Breast Cancer** ($N=565, d=30, k=2$) | Nyström (same rank r=2) | 0.775 ± 0.098 | 0.333 ± 0.192 | 0.258 ± 0.163 | 1,130 | 315 | 6.67% | — | — | 0.0 | 7.9 |
| **Breast Cancer** ($N=565, d=30, k=2$) | Nyström (full anchor a=4) | 0.801 ± 0.105 | 0.401 ± 0.222 | 0.333 ± 0.191 | 2,260 | 315 | 13.33% | — | — | 0.0 | 7.7 |
| **Breast Cancer** ($N=565, d=30, k=2$) | DML (c=20/node) | 0.732 ± 0.051 | 0.191 ± 0.107 | 0.218 ± 0.095 | 3,000 | 315 | 17.70% | — | — | 5.5 | 13.0 |
| **Digits** ($N=1777, d=64, k=10$) | Centralized SC (Upper Bound) | 0.782 ± 0.005 | 0.652 ± 0.003 | 0.725 ± 0.002 | 113,728 | 0 | 100.00% | — | — | 0.0 | 1345.4 |
| **Digits** ($N=1777, d=64, k=10$) | LLSA (Variant B, r=10) | 0.778 ± 0.010 | 0.641 ± 0.013 | 0.708 ± 0.012 | 18,770 | 10 | 16.50% | 1.0000 | 0.008 | 19.3 | 87.3 |
| **Digits** ($N=1777, d=64, k=10$) | LLSA (NoAlign, r=10) | 0.315 ± 0.032 | 0.118 ± 0.020 | 0.215 ± 0.026 | 18,770 | 10 | 16.50% | 1.09e+14 | — | 19.3 | 112.4 |
| **Digits** ($N=1777, d=64, k=10$) | Nyström (same rank r=10) | 0.713 ± 0.045 | 0.561 ± 0.045 | 0.651 ± 0.033 | 17,770 | 10 | 15.62% | — | — | 0.3 | 70.9 |
| **Digits** ($N=1777, d=64, k=10$) | Nyström (full anchor a=20) | 0.756 ± 0.031 | 0.602 ± 0.033 | 0.680 ± 0.022 | 35,540 | 10 | 31.25% | — | — | 0.2 | 74.8 |
| **Digits** ($N=1777, d=64, k=10$) | DML (c=20/node) | 0.748 ± 0.040 | 0.647 ± 0.027 | 0.738 ± 0.011 | 6,400 | 10 | 5.63% | — | — | 10.8 | 28.7 |
| **USPS** ($N=9278, d=256, k=10$) | Centralized SC (Upper Bound) | 0.702 ± 0.000 | 0.591 ± 0.001 | 0.657 ± 0.000 | 2,375,168 | 0 | 100.00% | — | — | 0.0 | 16269.0 |
| **USPS** ($N=9278, d=256, k=10$) | LLSA (Variant B, r=10) | 0.700 ± 0.003 | 0.588 ± 0.003 | 0.654 ± 0.004 | 93,780 | 10 | 3.95% | 1.0000 | 0.007 | 345.8 | 595.7 |
| **USPS** ($N=9278, d=256, k=10$) | LLSA (NoAlign, r=10) | 0.618 ± 0.034 (rand $v_0$: 0.332) | 0.455 ± 0.049 (rand $v_0$: 0.146) | 0.530 ± 0.043 (rand $v_0$: 0.239) | 93,780 | 10 | 3.95% | 1.93e+15 | — | 341.2 | 901.5 |
| **USPS** ($N=9278, d=256, k=10$) | Nyström (same rank r=10) | 0.618 ± 0.040 | 0.479 ± 0.024 | 0.560 ± 0.009 | 92,780 | 10 | 3.91% | — | — | 2.6 | 342.0 |
| **USPS** ($N=9278, d=256, k=10$) | Nyström (full anchor a=20) | 0.680 ± 0.021 | 0.548 ± 0.031 | 0.614 ± 0.027 | 185,560 | 10 | 7.81% | — | — | 2.5 | 305.1 |
| **USPS** ($N=9278, d=256, k=10$) | DML (c=20/node) | 0.658 ± 0.034 | 0.535 ± 0.042 | 0.622 ± 0.028 | 25,600 | 10 | 1.08% | — | — | 141.4 | 158.6 |
| **USPS** ($N=9278, d=256, k=10$) | DML (c=50/node) | 0.682 ± 0.025 | 0.555 ± 0.035 | 0.657 ± 0.016 | 64,000 | 10 | 2.69% | — | — | 232.3 | 262.3 |
| **USPS** ($N=9278, d=256, k=10$) | DML (c=80/node) | 0.691 ± 0.010 | 0.561 ± 0.020 | 0.667 ± 0.007 | 102,400 | 10 | 4.31% | — | — | 316.2 | 365.2 |

---

## Table 9: Same-Factor 5-Way Paired Ablation & Controlled Rank Increase (Stages 7 & 8)

- **Setup (Table 9a)**: Identical per-seed local factorization and aligned factor $F$ across all 5 branches (`n_init=20`, 10 seeds × 4 public datasets = **40 paired runs**, $r = k, a = 2k, m = 5, s = 1.0$).
- **Important Numerical Audit Note on Mean ARI Gain**:
  - Under the **5-way fixed-$v_0$ paired protocol** (`stage7_same_factor_main_40seeds.csv` + `stage8_reviewer/whitening.csv`), the per-dataset paired ARI gains of `Full LLSA (Variant B)` over `NoAlign + LLSA-B` are: Wine `+0.383`, Breast Cancer `+0.620`, Digits `+0.523`, USPS `+0.133`, yielding a **4-dataset mean ARI gain of `+0.415`** (`+0.414504` exact, **40/40 wins**).
  - Under the **Stage 6 random-$v_0$ protocol** (`stage6_real_datasets_refined.csv`), USPS `NoAlign` drops to `0.146` (`0.146485`), so the **USPS-only gain is `0.588 - 0.146 = +0.442`** (`+0.441105` exact), and the 4-dataset mean is **`+0.492`** (`+0.491558` exact).
  - Please do **not** label `+0.442` as the 4-dataset mean of the 5-way fixed-$v_0$ ablation; the exact 4-dataset mean of Table 9a is **`+0.415`** (or `+0.492` under Stage 6 random $v_0$, where `+0.441`/`+0.442` is USPS alone).
- **Sources**: `results/stage7_rebuttal/stage7_same_factor_main_40seeds.csv`, `results/stage8_reviewer/whitening.csv`, `results/stage8_reviewer/controlled_rank.csv`.

### Table 9(a): Same-Factor 5-Way Paired Ablation ($r = k$, 10 Seeds per Dataset, 40 Paired Runs Total)

| Dataset | NoAlign + LLSA-B (ARI) | Aligned $F$ + $k$-means (ARI) | RowNorm($F$) + $k$-means (ARI) | Plain Whitening + $k$-means (ARI) | Full LLSA (Variant B) (ARI) | $\Delta$ARI (Full $-$ NoAlign) | $\Delta$ARI (Full $-$ Aligned $F$) | $\Delta$ARI (Full $-$ Plain Whitening) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Wine** | 0.502 ± 0.113 | 0.875 ± 0.025 | 0.859 ± 0.028 | 0.879 ± 0.030 | **0.885 ± 0.029** | **+0.383** | +0.011 | +0.0063 |
| **Breast Cancer** | 0.096 ± 0.121 | 0.673 ± 0.014 | 0.680 ± 0.017 | 0.707 ± 0.023 | **0.716 ± 0.016** | **+0.620** | +0.043 | +0.0087 |
| **Digits** | 0.118 ± 0.020 | 0.648 ± 0.013 | 0.647 ± 0.013 | 0.644 ± 0.013 | **0.641 ± 0.013** | **+0.523** | -0.008 | -0.0032 |
| **USPS** | 0.455 ± 0.049 | 0.534 ± 0.002 | 0.531 ± 0.003 | 0.587 ± 0.003 | **0.588 ± 0.003** | **+0.133** | +0.053 | +0.0006 |
| **4-Dataset Mean / Wins (40 runs)** | — | — | — | — | — | **+0.415** (40/40) | **+0.025** (29/40) | **+0.0031** (19/40) |

### Table 9(b): Fixed-Anchor Controlled Rank Increase ($a = 2(k+2)$ Fixed, $r = k$ vs. $r = k+2$, 10 Seeds)

| Dataset | Fixed $a$ | Private $N$ | $r = k$ ARI (mean ± SD) | $r = k+2$ ARI (mean ± SD) | Paired Mean $\Delta$ARI ($r=k+2$ minus $r=k$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Wine** | 10 | 168 | 0.861 ± 0.032 | 0.848 ± 0.045 | -0.0133 |
| **Breast Cancer** | 8 | 561 | 0.721 ± 0.009 | 0.716 ± 0.012 | -0.0048 |
| **Digits** | 24 | 1,773 | 0.640 ± 0.017 | 0.643 ± 0.013 | +0.0027 |
| **USPS** | 24 | 9,274 | 0.589 ± 0.005 | 0.594 ± 0.001 | +0.0051 |

---

## Table 10: Directional Communication Scalar Accounting (Stages 6 & 7)

- **Accounting Convention**: Init Upload = $2m$ bandwidth statistics ($+ m(2d+1)$ Z-score sufficient statistics for Wine & Breast Cancer). Init Download (preinstalled anchors) = $m$ bandwidth replies ($+ 2md$ Z-score broadcast for Wine & Breast Cancer). If public anchors are unicast by the server to all $m$ nodes, add $mad$ scalars for LLSA and Nyström (USPS: $5 \times 20 \times 256 = 25,600$).
- **Sources**: `results/stage6_real_datasets_refined.csv`, `results/stage7_rebuttal/summary.md`.

| Dataset ($N, d, k, m=5$) | Method | Init Up | Init Down (no $mad$) | Main Up | Main Down | Total Up | Two-Way (preinstalled) | Anchor Broadcast $mad$ | Two-Way (incl. $mad$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Wine** ($N=172, d=13, k=3$) | LLSA (Variant B, r=k) | 145 | 135 | 606 | 0 | 751 | 886 | 390 | 1,276 |
| **Wine** ($N=172, d=13, k=3$) | Nyström (same rank r=k) | 145 | 135 | 516 | 90 | 661 | 886 | 390 | 1,276 |
| **Wine** ($N=172, d=13, k=3$) | Nyström (full anchor a=2k) | 145 | 135 | 1,032 | 180 | 1,177 | 1,492 | 390 | 1,882 |
| **Wine** ($N=172, d=13, k=3$) | DML (c=20/node) | 145 | 135 | 1,300 | 100 | 1,445 | 1,680 | 0 | 1,680 |
| **Breast Cancer** ($N=565, d=30, k=2$) | LLSA (Variant B, r=k) | 315 | 305 | 1,170 | 0 | 1,485 | 1,790 | 600 | 2,390 |
| **Breast Cancer** ($N=565, d=30, k=2$) | Nyström (same rank r=k) | 315 | 305 | 1,130 | 40 | 1,445 | 1,790 | 600 | 2,390 |
| **Breast Cancer** ($N=565, d=30, k=2$) | Nyström (full anchor a=2k) | 315 | 305 | 2,260 | 80 | 2,575 | 2,960 | 600 | 3,560 |
| **Breast Cancer** ($N=565, d=30, k=2$) | DML (c=20/node) | 315 | 305 | 3,000 | 100 | 3,315 | 3,720 | 0 | 3,720 |
| **Digits** ($N=1,777, d=64, k=10$) | LLSA (Variant B, r=k) | 10 | 5 | 18,770 | 0 | 18,780 | 18,785 | 6,400 | 25,185 |
| **Digits** ($N=1,777, d=64, k=10$) | Nyström (same rank r=k) | 10 | 5 | 17,770 | 1,000 | 17,780 | 18,785 | 6,400 | 25,185 |
| **Digits** ($N=1,777, d=64, k=10$) | Nyström (full anchor a=2k) | 10 | 5 | 35,540 | 2,000 | 35,550 | 37,555 | 6,400 | 43,955 |
| **Digits** ($N=1,777, d=64, k=10$) | DML (c=20/node) | 10 | 5 | 6,400 | 100 | 6,410 | 6,515 | 0 | 6,515 |
| **USPS** ($N=9,278, d=256, k=10$) | LLSA (Variant B, r=k) | 10 | 5 | 93,780 | 0 | 93,790 | 93,795 | 25,600 | 119,395 |
| **USPS** ($N=9,278, d=256, k=10$) | Nyström (same rank r=k) | 10 | 5 | 92,780 | 1,000 | 92,790 | 93,795 | 25,600 | 119,395 |
| **USPS** ($N=9,278, d=256, k=10$) | Nyström (full anchor a=2k) | 10 | 5 | 185,560 | 2,000 | 185,570 | 187,575 | 25,600 | 213,175 |
| **USPS** ($N=9,278, d=256, k=10$) | DML (c=20/node) | 10 | 5 | 25,600 | 100 | 25,610 | 25,715 | 0 | 25,715 |
| **USPS** ($N=9,278, d=256, k=10$) | DML (c=50/node) | 10 | 5 | 64,000 | 250 | 64,010 | 64,265 | 0 | 64,265 |
| **USPS** ($N=9,278, d=256, k=10$) | DML (c=80/node) | 10 | 5 | 102,400 | 400 | 102,410 | 102,815 | 0 | 102,815 |

---

## Table 11: USPS Communication--Accuracy Pareto & Nyström Landmark Sweep ($a \in \{20, 50, 100\}$, Stage 6 / 8b)

- **Setup**: USPS ($N_0 = 9,298, d = 256, k = 10, m = 5, s = 1.0$, **10 seeds** `0..9`). Zero-overlap holdout protocol: evaluation set size is $N = N_0 - a$ (`9,278` for $a=20$, `9,248` for $a=50$, `9,198` for $a=100$).
- **Two-Way Volume Note**: `Two-Way (excl. reply)` = `Init Up (10)` + `Main Up` + `Main Down` + `mad` (matches `total_comm_with_mad` in `usps_nystrom_sweep.csv` and Fig. 6(b) `119.39k` / `158.99k` / `224.99k`); adding the `5` bandwidth-reply scalars gives `Two-Way (incl. reply)` (`119,395`, `158,995`, `224,995`).
- **Sources**: `results/stage8b_tier2/usps_nystrom_sweep.csv`, `results/stage6_real_datasets_refined.csv`.

| Method | Anchors $a$ | Eval Set $N$ | ACC (mean ± SD) | ARI (mean ± SD) | NMI (mean ± SD) | Main Upload | Main Download | Init Anchor $mad$ | Two-Way (excl. 5 reply) | Two-Way (incl. 5 reply) | Parallel Time (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Centralized SC (Ref.) | 20 (held out) | 9,278 | 0.702 ± 0.000 | 0.591 ± 0.001 | 0.657 ± 0.000 | 2,375,168 | 0 | 0 | 2,375,168 | 2,375,168 | 16269.0 |
| **LLSA (Variant B, r=10)** | **20** | **9,278** | **0.700 ± 0.003** | **0.588 ± 0.003** | **0.654 ± 0.004** | **93,780** | **0** | **25,600** | **119,390** | **119,395** | 595.7 |
| Nyström (same rank r=10, a=20) | 20 | 9,278 | 0.618 ± 0.040 | 0.479 ± 0.024 | 0.560 ± 0.009 | 92,780 | 1,000 | 25,600 | 119,390 | 119,395 | 304.4 |
| Nyström (same rank r=10, a=50) | 50 | 9,248 | 0.666 ± 0.041 | 0.536 ± 0.027 | 0.609 ± 0.023 | 92,480 | 2,500 | 64,000 | 158,990 | 158,995 | 304.0 |
| Nyström (same rank r=10, a=100) | 100 | 9,198 | 0.690 ± 0.022 | 0.570 ± 0.032 | 0.639 ± 0.027 | 91,980 | 5,000 | 128,000 | 224,990 | 224,995 | 294.6 |
| Nyström (full anchor a=20) | 20 | 9,278 | 0.680 ± 0.021 | 0.548 ± 0.031 | 0.614 ± 0.027 | 185,560 | 2,000 | 25,600 | 213,170 | 213,175 | 305.1 |
| DML (c=20/node, 100 pts) | — | 9,278 | 0.658 ± 0.034 | 0.535 ± 0.042 | 0.622 ± 0.028 | 25,600 | 100 | 0 | 25,710 | 25,715 | 158.6 |
| DML (c=50/node, 250 pts) | — | 9,278 | 0.682 ± 0.025 | 0.555 ± 0.035 | 0.657 ± 0.016 | 64,000 | 250 | 0 | 64,260 | 64,265 | 262.3 |
| DML (c=80/node, 400 pts) | — | 9,278 | 0.691 ± 0.010 | 0.561 ± 0.020 | 0.667 ± 0.007 | 102,400 | 400 | 0 | 102,810 | 102,815 | 365.2 |

---

## Table 12: Single-Stress Half-Bandwidth Denoising & Breast Cancer Shift Localization (Stages 7 & 8)

- **Sources**: `results/stage7_rebuttal/stage7_single_stress_summary.csv`, `results/stage8_reviewer/fixed_bandwidth.csv`, `results/stage8_reviewer/reference_nodes.csv`, `results/stage8_reviewer/best_reference.csv` (10 seeds each).

### Table 12(a): Single-Stress Regimes (`random, s=0.5` Half-Bandwidth & `feature_shift, s=1.0`, 10 Seeds)

| Dataset | Regime | Method | ARI (mean ± SD) | ACC (mean ± SD) | NMI (mean ± SD) | Parallel Time (ms) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Wine** | `random_s0.5` | Centralized | 0.937 ± 0.009 | 0.980 ± 0.003 | 0.916 ± 0.010 | 9.2 |
| **Wine** | `random_s0.5` | LLSA_B | 0.882 ± 0.028 | 0.961 ± 0.010 | 0.855 ± 0.028 | 7.6 |
| **Wine** | `random_s0.5` | DML | 0.899 ± 0.036 | 0.967 ± 0.012 | 0.872 ± 0.041 | 14.1 |
| **Wine** | `feature_shift_s1.0` | Centralized | 0.927 ± 0.012 | 0.977 ± 0.004 | 0.906 ± 0.015 | 9.4 |
| **Wine** | `feature_shift_s1.0` | LLSA_B | 0.617 ± 0.192 | 0.835 ± 0.106 | 0.600 ± 0.158 | 8.5 |
| **Wine** | `feature_shift_s1.0` | DML | 0.921 ± 0.029 | 0.974 ± 0.010 | 0.900 ± 0.033 | 13.0 |
| **Breast Cancer** | `random_s0.5` | Centralized | 0.005 ± 0.000 | 0.629 ± 0.001 | 0.010 ± 0.000 | 50.1 |
| **Breast Cancer** | `random_s0.5` | LLSA_B | 0.677 ± 0.030 | 0.912 ± 0.009 | 0.563 ± 0.027 | 9.0 |
| **Breast Cancer** | `random_s0.5` | DML | 0.005 ± 0.000 | 0.629 ± 0.001 | 0.010 ± 0.000 | 12.6 |
| **Breast Cancer** | `feature_shift_s1.0` | Centralized | 0.065 ± 0.001 | 0.668 ± 0.001 | 0.091 ± 0.002 | 52.1 |
| **Breast Cancer** | `feature_shift_s1.0` | LLSA_B | 0.058 ± 0.051 | 0.621 ± 0.046 | 0.049 ± 0.037 | 10.1 |
| **Breast Cancer** | `feature_shift_s1.0` | DML | 0.007 ± 0.000 | 0.631 ± 0.001 | 0.015 ± 0.000 | 12.2 |
| **Digits** | `random_s0.5` | Centralized | 0.662 ± 0.002 | 0.786 ± 0.002 | 0.727 ± 0.001 | 1574.1 |
| **Digits** | `random_s0.5` | LLSA_B | 0.648 ± 0.024 | 0.777 ± 0.022 | 0.714 ± 0.015 | 98.4 |
| **Digits** | `random_s0.5` | DML | 0.626 ± 0.029 | 0.726 ± 0.030 | 0.735 ± 0.016 | 32.0 |
| **Digits** | `feature_shift_s1.0` | Centralized | 0.653 ± 0.002 | 0.783 ± 0.004 | 0.725 ± 0.002 | 1563.1 |
| **Digits** | `feature_shift_s1.0` | LLSA_B | 0.535 ± 0.036 | 0.685 ± 0.050 | 0.632 ± 0.024 | 113.0 |
| **Digits** | `feature_shift_s1.0` | DML | 0.657 ± 0.027 | 0.764 ± 0.038 | 0.739 ± 0.017 | 32.3 |
| **USPS** | `random_s0.5` | Centralized | 0.534 ± 0.000 | 0.664 ± 0.000 | 0.611 ± 0.000 | 18559.4 |
| **USPS** | `random_s0.5` | LLSA_B | 0.547 ± 0.002 | 0.668 ± 0.002 | 0.625 ± 0.001 | 788.6 |
| **USPS** | `random_s0.5` | DML | 0.532 ± 0.032 | 0.652 ± 0.028 | 0.624 ± 0.017 | 209.5 |
| **USPS** | `feature_shift_s1.0` | Centralized | 0.577 ± 0.001 | 0.692 ± 0.000 | 0.648 ± 0.000 | 16834.0 |
| **USPS** | `feature_shift_s1.0` | LLSA_B | 0.559 ± 0.019 | 0.691 ± 0.009 | 0.624 ± 0.018 | 684.5 |
| **USPS** | `feature_shift_s1.0` | DML | 0.593 ± 0.020 | 0.701 ± 0.018 | 0.674 ± 0.016 | 176.7 |

### Table 12(b): Breast Cancer Feature-Shift Fixed-Bandwidth Control ($N=565$, 10 Seeds)

| Setting | Mean $\sigma$ | Centralized SC ARI (mean ± SD) | LLSA (Variant B) ARI (mean ± SD) |
| :--- | :---: | :---: | :---: |
| (a) Random split + re-estimated $\sigma$ | 7.0173 | 0.713 ± 0.003 | 0.716 ± 0.016 |
| (b) Feature-shift split + re-estimated $\sigma$ | 5.6101 | 0.065 ± 0.001 | 0.058 ± 0.051 |
| (c) Feature-shift split + fixed random-split $\sigma$ | 7.0173 | 0.713 ± 0.003 | 0.069 ± 0.054 |

### Table 12(c): Breast Cancer Reference-Node Rotation Diagnostics under Setting (c) (10 Seeds)

| Reference Node $b$ | Mean ARI (mean ± SD) | Mean Max Anchor Residual $\|\cdot\|_F$ |
| :---: | :---: | :---: |
| `0` | 0.069 ± 0.054 | 0.6920 |
| `1` | 0.065 ± 0.055 | 0.6636 |
| `2` | 0.064 ± 0.055 | 0.6282 |
| `3` | 0.067 ± 0.055 | 0.4476 |
| `4` | 0.067 ± 0.056 | 0.7016 |
| Oracle best per seed | 0.070 ± 0.054 | 0.6882 |

---

## Table 13. Partition and bandwidth

The synthetic data have 300 private samples per component in six dimensions. Centers are −2, 0 and 2 times the all-ones vector. Covariances are identity. Six anchors come from a separate balanced pool of 300. N=900, m=5, k=r=3, s=0.5.
Breast Cancer has N=565, d=30, m=5, k=r=2, a=4, s=1. Both datasets use private population z-scores and fixed anchor and evaluation sets within each seed.
Moderate and severe shifts sort standardized PC1 scores plus Gaussian noise (SD 1 and 0.35). Arrows compare weighted within-worker mean distance with global RMS distance. M is the maximum pairwise sine distance at the RMS bandwidth. The pair mean includes all ten pairs.

Alarms count seeds under local → RMS bandwidth. No trial is excluded or switched to clipping.

| Dataset | Split | Local σ | RMS σ | M | Pair mean | Central ARI | LLSA B ARI | Paired Δ | Alarms |
|---|---|---|---|---|---|---|---|---|---|
| Synthetic | IID | 1.5688 ± 0.0023 | 1.7321 ± 0.0000 | 0.269 ± 0.026 | 0.212 | 0.970 → 0.967 | 0.971 → 0.967 | -0.004 | 0 → 0 |
| Synthetic | Moderate | 1.2447 ± 0.0199 | 1.7321 ± 0.0000 | 1.000 ± 0.000 | 0.825 | 0.973 → 0.967 | 0.314 → 0.647 | +0.333 | 10 → 6 |
| Synthetic | Severe | 0.9412 ± 0.0105 | 1.7321 ± 0.0000 | 1.000 ± 0.000 | 0.989 | 0.976 → 0.967 | 0.065 → 0.219 | +0.154 | 10 → 5 |
| Breast Cancer | IID | 7.0173 ± 0.0077 | 7.7460 ± 0.0000 | 0.356 ± 0.103 | 0.250 | 0.713 → 0.714 | 0.716 → 0.712 | -0.004 | 0 → 0 |
| Breast Cancer | Moderate | 6.2816 ± 0.0450 | 7.7460 ± 0.0000 | 0.959 ± 0.045 | 0.693 | 0.689 → 0.714 | 0.064 → 0.450 | +0.386 | 9 → 3 |
| Breast Cancer | Severe | 5.6101 ± 0.0180 | 7.7460 ± 0.0000 | 0.955 ± 0.019 | 0.701 | 0.065 → 0.714 | 0.058 → 0.066 | +0.008 | 1 → 0 |

Maximum absolute RMS discrepancy versus direct distances = 8.882e-16.

---

## Table 14: Dual-Stress (`feature_shift, s=0.5`) Per-Seed AutoSwitch & Subset Diagnostics (Stage 7)

- **Source**: `results/stage7_rebuttal/stage7_autoswitch_per_seed.csv` (SHA-256: `51dcf009c4a67223036349a312c85ac448a10e94e0ae6ada69e28d5bb8beab35`) and `results/stage7_rebuttal/table13_timings.csv`.
- **Alarm Condition**: $\lambda_{\max}(G) > 1.01 \lor d_{\min} \le 0$. `Savings = 100 × (1 − AutoSwitch / Always_A)` (`Speedup = Always_A / AutoSwitch`).
- **Key Verified Headlines**:
  - **USPS (all 10 seeds, 6/10 alarms)**: `AutoSwitch` = `2,841.9 ms` vs. `Always_A_clip` = `3,905.8 ms` → **`27.24%` runtime savings** (`72.76%` of `Always_A` time, **`1.37x` speedup**) while recovering ARI from `0.340` (`Always_B`) to `0.395` (`AutoSwitch`, vs. `0.401` `Always_A`).
  - **Digits (all 10 seeds, 0/10 alarms)**: `AutoSwitch` = `96.3 ms` vs. `Always_A_clip` = `1,362.8 ms` → **`92.94%` runtime savings** (`7.06%` of `Always_A` time, **`14.2x` speedup**, exact `14.16x`).

### Table 14(a): All-Seed Strategy Comparison (10 Seeds per Dataset)

| Dataset | Alarms ($n/10$) | Strategy | ARI | ACC | NMI | Mean Parallel Time (ms) | Savings vs. Always_A | Speedup vs. Always_A |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Wine** | 9/10 | Always_B (Dual $O(Nr^2)$) | 0.103 | 0.486 | 0.121 | 39.3 | -161.36% | 0.38x |
| **Wine** | 9/10 | **AutoSwitch (Proposed)** | 0.329 | 0.684 | 0.327 | 52.0 | **-246.02%** | **0.29x** |
| **Wine** | 9/10 | Always_A_clip (Explicit) | 0.329 | 0.684 | 0.327 | 15.0 | 0.00% | 1.00x |
| **Breast Cancer** | 9/10 | Always_B (Dual $O(Nr^2)$) | 0.010 | 0.618 | 0.020 | 10.0 | 79.96% | 4.99x |
| **Breast Cancer** | 9/10 | **AutoSwitch (Proposed)** | 0.061 | 0.610 | 0.046 | 53.3 | **-6.81%** | **0.94x** |
| **Breast Cancer** | 9/10 | Always_A_clip (Explicit) | 0.061 | 0.610 | 0.046 | 49.9 | 0.00% | 1.00x |
| **Digits** | 0/10 | Always_B (Dual $O(Nr^2)$) | 0.409 | 0.580 | 0.533 | 96.3 | 92.94% | 14.16x |
| **Digits** | 0/10 | **AutoSwitch (Proposed)** | 0.409 | 0.580 | 0.533 | 96.3 | **92.94%** | **14.16x** |
| **Digits** | 0/10 | Always_A_clip (Explicit) | 0.421 | 0.592 | 0.541 | 1362.8 | 0.00% | 1.00x |
| **USPS** | 6/10 | Always_B (Dual $O(Nr^2)$) | 0.340 | 0.521 | 0.453 | 768.7 | 80.32% | 5.08x |
| **USPS** | 6/10 | **AutoSwitch (Proposed)** | 0.395 | 0.582 | 0.499 | 2841.9 | **27.24%** | **1.37x** |
| **USPS** | 6/10 | Always_A_clip (Explicit) | 0.401 | 0.586 | 0.505 | 3905.8 | 0.00% | 1.00x |

### Table 14(b): Paired Alarmed vs. Unalarmed Subsets (Same Factor $F$)

| Dataset | Subset | $n$ | Always_B ARI | Always_A ARI | $\Delta$ARI (A$-$B) | Always_B (ms) | AutoSwitch (ms) | Always_A (ms) | Savings vs. Always_A |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Wine** | `alarm` | 9 | 0.076 | 0.328 | +0.251 | 42.1 | 56.3 | 15.0 | -275.34% |
| **Wine** | `no_alarm` | 1 | 0.342 | 0.342 | +0.000 | 13.5 | 13.5 | 15.3 | 12.09% |
| **Breast Cancer** | `alarm` | 9 | 0.010 | 0.066 | +0.056 | 10.0 | 58.1 | 50.0 | -16.15% |
| **Breast Cancer** | `no_alarm` | 1 | 0.013 | 0.013 | +0.000 | 10.0 | 10.0 | 48.7 | 79.45% |
| **Digits** | `alarm` | 0 | — | — | — | — | — | — | — |
| **Digits** | `no_alarm` | 10 | 0.409 | 0.421 | +0.012 | 96.3 | 96.3 | 1362.8 | 92.94% |
| **USPS** | `alarm` | 6 | 0.309 | 0.400 | +0.092 | 735.6 | 4191.0 | 3798.8 | -10.32% |
| **USPS** | `no_alarm` | 4 | 0.387 | 0.402 | +0.016 | 818.2 | 818.2 | 4066.4 | 79.88% |

---

## Table 15: Full-Scale MNIST Scalability Benchmark (Stage 9, Colab)

- **Setup**: OpenML `mnist_784` v1 ($N_0 = 70,000, N = 69,980$ private evaluation samples, $d = 784, k = r = 10, a = 20, m = 20, s = 1.0$, **3 seeds** `0, 1, 2`).
- **Hardware Environment**: Intel Xeon CPU @ 2.20 GHz, 8 logical CPUs, 54.75 GB RAM, Python 3.13.18, NumPy 2.4.6, SciPy 1.16.3, scikit-learn 1.6.1, single-threaded BLAS/OpenMP (`OMP_NUM_THREADS=1`).
- **Centralized Exclusion Note**: Centralized SC is excluded by protocol design because a single $69,980 \times 69,980$ `float64` dense affinity matrix requires **39.178 GB** (`> 39.2 GB`) before Laplacian/eigensolver working arrays.
- **Source**: `results/stage9_mnist_colab/per_seed.csv`.

| Method | Status | ACC (mean ± SD) | ARI (mean ± SD) | NMI (mean ± SD) | Main Upload | Upload % | Main Download | Parallel Time (s) | Server Time (ms) | Peak RAM (MB) | $\rho_{\mathrm{axis}}$ | $\rho_{\mathrm{plane}}$ | $\lambda_{\max}(G)$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Centralized | OOM (>39.2 GB dense float64 kernel) | — | — | — | 54,864,320 | 100.00% | 0 | — | — | — | — | — | — |
| LLSA (Variant B, r=10) | ok | 0.547 ± 0.003 | 0.372 ± 0.002 | 0.480 ± 0.001 | 703,800 | 1.28% | 0 | 13.85 ± 1.50 | 3975.6 ± 410.6 | 324.63 ± 0.00 | 0.0037 ± 0.0014 | 0.0062 ± 0.0007 | 1.000000 |
| LLSA (NoAlign, r=10) | ok | 0.450 ± 0.019 | 0.277 ± 0.006 | 0.374 ± 0.009 | 703,800 | 1.28% | 0 | 16.59 ± 2.19 | 6714.5 ± 1501.3 | 324.63 ± 0.00 | — | — | 2.13e+15 |
| Nystrom (same rank, r=10) | ok | 0.449 ± 0.037 | 0.268 ± 0.030 | 0.372 ± 0.024 | 699,800 | 1.28% | 4,000 | 5.12 ± 1.92 | 5084.2 ± 1910.7 | 38.10 ± 0.00 | — | — | — |
| Nystrom (full anchor, a=20) | ok | 0.505 ± 0.043 | 0.316 ± 0.030 | 0.415 ± 0.012 | 1,399,600 | 2.55% | 8,000 | 5.16 ± 0.66 | 5133.4 ± 664.4 | 49.30 ± 0.00 | — | — | — |
| DML (c=20/node) | ok | 0.555 ± 0.022 | 0.386 ± 0.010 | 0.502 ± 0.010 | 313,600 | 0.57% | 400 | 2.65 ± 0.38 | 281.0 ± 24.7 | 46.63 ± 0.00 | — | — | — |

---

## Table 16. Anchor construction at s=1

Panel a uses the Stage 5a random-anchor mixture and Stage 7 Digits and USPS splits. The private blocks, bandwidth, rank, anchor count and final k-means seed are paired. Panel b uses the same private blocks for covariance controls. Each seed first takes the minimum last singular value and maximum condition number of the non-reference anchor cross-products. The table averages these extrema across seeds. The affinity column averages all private-to-anchor entries. The alarm count uses λmax > 1.01 or minimum degree ≤ 0. All scores use unclipped Variant B.

| Panel | Dataset | Generator | ACC | ARI | NMI | γ min | κ max | Mean affinity | Mean λmax | Alarms |
|---|---|---|---|---|---|---|---|---|---|---|
| a | 3-Cluster | held_out | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 3.28e-01 | 2.43e+02 | 0.609 | 1.0000 | 0/10 |
| a | 3-Cluster | gaussian_shrunk | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 4.33e-02 | 2.06e+02 | 0.681 | 1.0000 | 0/10 |
| a | 3-Cluster | sobol_box | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 4.12e-01 | 1.22e+01 | 0.581 | 1.0000 | 0/10 |
| a | 3-Cluster | noisy_centroids | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 5.32e-01 | 7.35e+00 | 0.573 | 1.0000 | 0/10 |
| a | Digits | held_out | 0.778 ± 0.010 | 0.641 ± 0.013 | 0.708 ± 0.012 | 4.98e-02 | 4.35e+02 | 0.606 | 1.0000 | 0/10 |
| a | Digits | gaussian_shrunk | 0.772 ± 0.012 | 0.633 ± 0.017 | 0.703 ± 0.012 | 4.42e-03 | 1.07e+04 | 0.727 | 1.0000 | 0/10 |
| a | Digits | sobol_box | 0.705 ± 0.026 | 0.570 ± 0.024 | 0.657 ± 0.015 | 4.91e-03 | 3.95e+03 | 0.517 | 1.0000 | 0/10 |
| a | Digits | noisy_centroids | 0.765 ± 0.021 | 0.629 ± 0.022 | 0.701 ± 0.016 | 4.55e-03 | 5.22e+03 | 0.678 | 1.0000 | 0/10 |
| a | USPS | held_out | 0.700 ± 0.003 | 0.588 ± 0.003 | 0.654 ± 0.004 | 3.94e-02 | 4.11e+02 | 0.608 | 1.0000 | 0/10 |
| a | USPS | gaussian_shrunk | 0.701 ± 0.003 | 0.587 ± 0.004 | 0.653 ± 0.005 | 1.66e-03 | 1.72e+04 | 0.723 | 1.0000 | 0/10 |
| a | USPS | sobol_box | 0.699 ± 0.003 | 0.585 ± 0.004 | 0.650 ± 0.004 | 1.21e-03 | 1.03e+04 | 0.458 | 1.0000 | 0/10 |
| a | USPS | noisy_centroids | 0.702 ± 0.001 | 0.588 ± 0.002 | 0.654 ± 0.003 | 1.13e-03 | 1.54e+04 | 0.659 | 1.0000 | 0/10 |
| b | Digits | gaussian_full | 0.767 ± 0.013 | 0.629 ± 0.015 | 0.701 ± 0.013 | 2.46e-02 | 1.08e+03 | 0.612 | 1.0000 | 0/10 |
| b | USPS | gaussian_diagonal | 0.701 ± 0.003 | 0.587 ± 0.004 | 0.653 ± 0.005 | 4.60e-03 | 4.04e+03 | 0.594 | 1.0000 | 0/10 |
| b | USPS | gaussian_full | 0.701 ± 0.003 | 0.588 ± 0.004 | 0.654 ± 0.004 | 4.48e-02 | 3.43e+02 | 0.603 | 1.0000 | 0/10 |
