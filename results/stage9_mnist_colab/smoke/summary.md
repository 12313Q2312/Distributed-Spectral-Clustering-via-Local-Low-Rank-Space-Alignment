# MNIST distributed spectral clustering

CPU: Intel64 Family 6 Model 197 Stepping 2, GenuineIntel; logical CPUs: 14 (14 available); system RAM: 33.75 GB; Python 3.14.2, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1; BLAS/OpenMP threads: 1.

Mode: smoke; N0=2000, N=1980, d=784, k=r=10, a=20, m=5, s=1; completed seeds: [0].

Mean ± sample SD; a single seed has no SD. Communication counts are main-stage scalars (public anchors preinstalled); upload % uses N × 784. Parallel time is slowest worker + server. Peak MB is tracemalloc peak for the method in the serial simulator, excluding input preparation and scoring. Both LLSA branches include the shared factorization peak and worker times. Axis/plane are the minimum anchor singular-value ratios across nonreference nodes.

Centralized is a protocol exclusion, not a measured OOM. In full mode the private dense kernel alone takes 39.178 GB (39.2 GB rounded); additional arrays increase the requirement. DML uses 20 representatives/node, 3 local initializations; all five methods use 20 initializations for their final 10-way clustering.

| Method | Status | ACC | ARI | NMI | Up | Up % | Down | Parallel s | Server ms | Peak MB | Axis ratio | Plane ratio | λmax(G) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Centralized | skipped (smoke protocol) | — | — | — | 1552320 | 100.000000 | 0 | — | — | — | — | — | — |
| LLSA (Variant B, r=10) | ok | 0.544949 | 0.348267 | 0.462742 | 20800 | 1.339930 | 0 | 0.210104 | 165.344700 | 6.900118 | 0.003307 | 0.004539 | 1.000000 |
| LLSA (NoAlign, r=10) | ok | 0.347980 | 0.153810 | 0.241825 | 20800 | 1.339930 | 0 | 0.206184 | 161.424200 | 6.900118 | — | — | 1.000000 |
| Nystrom (same rank, r=10) | ok | 0.425758 | 0.231220 | 0.356160 | 19800 | 1.275510 | 1000 | 0.127221 | 125.401800 | 1.151079 | — | — | — |
| Nystrom (full anchor, a=20) | ok | 0.464141 | 0.258481 | 0.384098 | 39600 | 2.551020 | 2000 | 0.131181 | 129.047600 | 1.470409 | — | — | — |
| DML (c=20/node) | ok | 0.570202 | 0.334773 | 0.462437 | 78400 | 5.050505 | 100 | 0.088883 | 38.471400 | 5.555800 | — | — | — |
