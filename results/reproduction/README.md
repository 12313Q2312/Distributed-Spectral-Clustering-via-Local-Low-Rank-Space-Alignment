# Reproduction notes

This directory records a separate rerun of the experiment code from [74f73f4](https://github.com/12313Q2312/Distributed-Spectral-Clustering-via-Local-Low-Rank-Space-Alignment/tree/74f73f460f0fff347936a76697e04d43014a1c13). Files in the parent results directories retain the original benchmark measurements. Reproduce in a separate checkout to preserve those files.

The rerun used Linux, AMD EPYC 9V74, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. Each process used one BLAS/OpenMP thread. Some stages overlapped in time. Timing is simulated on a single machine. Stage 9 used the 2,000-sample smoke test. We checked the full MNIST summary against the three archived Colab seeds without repeating that job.

## Figure 2 and narrow kernels

[Per-trial results](boundary_profiles.csv) cover missing-cluster anchors at s = 0.12. The count measures trials with ARI below 0.95. The experiments did not measure the number of axis sign flips.

| Profile | Mean Variant B ARI | Below 0.95 |
|---|---:|---:|
| Original archive | 0.868785 | 4/10 |
| OpenBLAS SkylakeX | 0.965920 | 1/10 |
| OpenBLAS Haswell | 0.901175 | 3/10 |
| SkylakeX-pinned | 0.965920 | 1/10 |
| Haswell-pinned | 0.901175 | 3/10 |

The two pinned profiles used NumPy 2.4.6, SciPy 1.17.1 and scikit-learn 1.9.1 on the same Linux host. The OpenBLAS profiles denote numerical kernels selected at process startup on this host. The mean weakest singular-value ratio was about 3 × 10⁻¹¹. The observed sensitivity limits the portability of exact counts at this setting. The original hardware and operating system were not re-created.

To inspect the boundary on another machine, run the following in the repository root. This prints the actual kernel selected by the runtime and computes the count from the per-trial scores.

```python
from statistics import mean
from threadpoolctl import threadpool_info
from experiments.stage5b_hard_scenarios import run_scenario4_boundary

print(threadpool_info())
rows = run_scenario4_boundary([])
ari = [float(r["ARI_B"]) for r in rows
       if r["anchor_mode"] == "missing_cluster" and float(r["sigma_scale"]) == .12]
assert len(ari) == 10
print(mean(ari), sum(x < .95 for x in ari))
```

## Tables 8–9 and initial vectors

The [original Stage 6 aggregate](../stage6_real_datasets_refined.csv) predates the fixed initial vector for the local eigensolver. The [rerun](stage6_fixed_v0.csv) uses the current all-ones vector. For USPS, changing the orientation of local factors can affect direct concatenation without alignment. Use the [Stage 7 pairs](../stage7_rebuttal/stage7_same_factor_main_40seeds.csv) for the same-factor comparison. Historical Stage 6 times describe that original run.

| USPS partition | s | Historical NoAlign ARI | Fixed-initialization NoAlign ARI |
|---|---:|---:|---:|
| Random | 1 | 0.146485 | 0.454701 |
| Random | 0.5 | 0.151968 | 0.491212 |
| Feature shift | 1 | 0.141824 | 0.142140 |
| Feature shift | 0.5 | 0.124172 | 0.121144 |

Aligned LLSA B reached 0.587590 mean ARI on the main USPS benchmark in both runs. Under combined stress, the historical and rerun Stage 6 means were 0.339824 and 0.339808.

## Table 14 and Figure 7

The [rerun](autoswitch_rerun.csv) and [archive](../stage7_rebuttal/stage7_autoswitch_per_seed.csv) agree on all 40 alarm decisions and AutoSwitch ARIs. USPS seed 6 had a small Always B difference (0.364237 vs. 0.364110). In the separate timing rerun, USPS AutoSwitch and Always A took 1,885.3 and 2,443.5 ms on average, a 22.85% saving. The paper reports the original 2,841.9 and 3,905.8 ms and 27.24% saving. These are hardware-dependent measurements.

Figure 7(a) uses random partitions with half bandwidth for Breast Cancer and feature shift with standard bandwidth for Wine, Digits and USPS. Figure 7(b) compares three strategies using the mean ARI under both stresses. Table 14 also reports runtime.

## Experimental details for the manuscript

- **Table 7.** For d = 50 and 100, we sampled three centers uniformly in the d-dimensional box [−5.4/√d, 5.4/√d]ᵈ subject to a minimum separation of 2.7. The clusters were isotropic Gaussians with unit within-cluster variance. The bandwidth multiplier was 0.5.
- **Table 11.** Figure 6(b) includes 2m uploaded bandwidth statistics, m scalar replies, mad anchor unicasts when applicable and both main-stage directions. The Stage 8b column `total_comm_with_mad` excludes the replies. Add m exactly once. At a = 20 the paper uses the main Stage 6 Nyström timing. The larger landmark budgets use Stage 8b.
- **Table 12.** At the fixed random-split bandwidth under severe feature shift, Breast Cancer mean ARI ranged from 0.064 to 0.069 across the five reference workers. Selecting the best reference separately for each seed yielded 0.070.
