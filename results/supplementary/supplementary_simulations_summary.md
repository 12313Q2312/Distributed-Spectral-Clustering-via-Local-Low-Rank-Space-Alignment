# Supplementary shift and anchor benchmarks

These are replacement runs for the revised manuscript. Seeds 0–9 use sample SD (ddof=1).
The original supplementary generator and logs were absent from the prior archive.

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
