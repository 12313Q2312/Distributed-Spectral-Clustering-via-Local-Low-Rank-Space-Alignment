# Reproducing the supplementary benchmarks

This archive contains fresh runs for Tables 13 and 16 of the revised English manuscript. The earlier commit `4b52ade5b3ff02f5ec5ecb662112d6a7043ba91c` contained the stage benchmarks but lacked the supplementary runner and its original logs. The six-dimensional mixture below defines the new experiment. Earlier draft values should not be combined with this series.

From the repository root, use the [runner](../../experiments/run_supplementary_simulations.py) after installing the project dependencies.

```bash
python -m experiments.run_supplementary_simulations --output-dir ./new-supplementary
python -m experiments.run_supplementary_simulations --summarize-only
```

The first command fits only these two tables in a separate directory. The second checks the archived seed grid and paired inputs, then rebuilds the two summary CSVs and [Markdown report](supplementary_simulations_summary.md). It requires no dataset downloads. See [environment.json](environment.json) for package versions, script SHA-256 and input matrix fingerprints. Scores can vary with numerical libraries. Each reported SD uses nine degrees of freedom.

## Table 13

[Per-seed CSV](table13_per_seed.csv) · [Summary CSV](table13_summary.csv)

Each of ten seeds (0–9) produces three balanced partitions of the same private samples and uses the same anchors. There are 60 rows. The data hashes refer to the original feature arrays before partition-dependent floating-point summation.

- **Synthetic.** For seed j, use NumPy's default generator seeded with 2026+j. Draw 300 observations per component in six dimensions from Gaussians with identity covariance and centers −2, 0 and 2 times the all-ones vector. Shuffle the 900 rows. Independently draw 100 more per component with the same generator and choose six ordered anchors uniformly without replacement from this pool. Use five workers, k=r=3 and s=0.5.
- **Breast Cancer.** Use the Stage 7 holdout draw with seed j, leaving 565 private observations and four anchors. Use five workers, d=30, k=r=2 and s=1.
- **Partitions.** The synthetic split generator starts at seed j. Breast Cancer continues from its holdout draw. For IID, shuffle and split evenly. For feature shift, use the standardized first principal component score with independent Gaussian noise of SD 1 or 0.35, reusing the same standard-normal draws at both scales. Each partition standardizes features and anchors using only the private data's global population moments.
- **Bandwidth.** Compare the sample-count-weighted average of within-worker mean distances with the global RMS over all ordered pairs including self-pairs. Multiply both by s. The latter is checked against direct pairwise distances and the standardized-data identity. Cluster the same private rows with centralized spectral clustering and LLSA B for each bandwidth. Compute the ARI difference within each seed before averaging. Keep every observation and every run, including spectral alarms.
- **Offline diagnostic.** At the RMS bandwidth, form the cross-Gram block between each pair of augmented workers. If the retained local factor is Φᵢ and its eigenvalue matrix is Λᵢ, set Cᵢ = Φᵢ Λᵢ⁻¹. The singular values of Cᵢᵀ Kᵢⱼ Cⱼ are the cosines of the principal angles in the common feature space. The ten columns named `sin_i_j` store the sine of each pair's largest angle. M takes the largest of those ten values. These cross-worker queries are offline measurements outside the distributed clustering protocol.

## Table 16

[Per-seed CSV](table16_per_seed.csv) · [Summary CSV](table16_summary.csv)

Panel (a) has 120 rows, with four generators on three datasets and ten seeds. Panel (b) adds 30 rows for the covariance controls. Within each seed, all methods use the same private blocks, s=1 bandwidth, largest-worker reference (first on ties), rank, anchor count and final k-means seed with 20 initializations. All use unclipped Variant B. Diagnostics record spectral alarms and the extrema of the non-reference anchor cross-product singular values and condition numbers before averaging across seeds.

| Input | Private N | d | m | k=r | a | Source |
|---|---:|---:|---:|---:|---:|---|
| Three clusters | 180 | 2 | 2 | 3 | 6 | [Stage 5a](../../experiments/stage5a_benchmark.py), random anchors at s=1 |
| Digits | 1,777 | 64 | 5 | 10 | 20 | [Stage 7](../../experiments/stage7_review_rebuttal.py), random split |
| USPS | 9,278 | 256 | 5 | 10 | 20 | Same Stage 7 protocol |

For the two-dimensional benchmark, Stage 5a draws centers uniformly from [−10,10]² with minimum separation 6, then generates 60 private observations and 100 independent pool observations per cluster with identity covariance. Image runs keep the reference holdout excluded even for alternative generators. USPS uses the stacked LIBSVM training and test arrays from the project cache. The loader can also fetch USPS if the cache is absent. Compare the matrix fingerprint to check the data source and row order.

All alternatives use summaries of the private blocks after preprocessing. The following seeds refer to repetition j and zero-based worker i.

- Gaussian generators share a standard-normal matrix with seed 20000+j. The shrunken and unshrunk diagonal scales are 0.5 and 1 times the population SDs. The full model uses the symmetric positive semidefinite square root of the population covariance. Negative eigenvalues from roundoff are clipped at zero.
- The scrambled Sobol sequence uses seed 30000+j. Use the first a points from the next power-of-two sample, mapped to the coordinatewise private bounding box. Constant coordinates stay fixed.
- Each worker fits a/m centroids with 20 starts and seed 40000+10j+i. Before pooling, add independent isotropic Gaussian noise with seed 50000+10j+i and component SD equal to half the root mean of the private coordinate variances. This perturbation has no formal differential privacy guarantee.

The reported mean affinity averages the Gaussian kernel over all N × a private-to-anchor pairs. The spectral alarm uses a leading eigenvalue above 1.01 or a nonpositive minimum degree. Auxiliary warnings for anchor conditioning are separate. No clipping or generator selection uses the class labels.
