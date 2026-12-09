# MNIST distributed spectral clustering

CPU: Intel(R) Xeon(R) CPU @ 2.20GHz; logical CPUs: 8 (8 available); system RAM: 54.75 GB; Python 3.13.18, NumPy 2.4.6, SciPy 1.16.3, scikit-learn 1.6.1; BLAS/OpenMP threads: 1.

Mode: full; N0=70000, N=69980, d=784, k=r=10, a=20, m=20, s=1; completed seeds: [0, 1, 2].

Mean ± sample SD; a single seed has no SD. Communication counts are main-stage scalars (public anchors preinstalled); upload % uses N × 784. Parallel time is slowest worker + server. Peak MB is tracemalloc peak for the method in the serial simulator, excluding input preparation and scoring. Both LLSA branches include the shared factorization peak and worker times. Axis/plane are the minimum anchor singular-value ratios across nonreference nodes.

Centralized is a protocol exclusion, not a measured OOM. In full mode the private dense kernel alone takes 39.178 GB (39.2 GB rounded); additional arrays increase the requirement. DML uses 20 representatives/node, 3 local initializations; all five methods use 20 initializations for their final 10-way clustering.

| Method | Status | ACC | ARI | NMI | Up | Up % | Down | Parallel s | Server ms | Peak MB | Axis ratio | Plane ratio | λmax(G) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Centralized | OOM (>39.2 GB dense float64 kernel) | — | — | — | 54864320 ± 0 | 100.000000 ± 0.000000 | 0 ± 0 | — | — | — | — | — | — |
| LLSA (Variant B, r=10) | ok | 0.546604 ± 0.002522 | 0.371830 ± 0.002136 | 0.479760 ± 0.000964 | 703800 ± 0 | 1.282801 ± 0.000000 | 0 ± 0 | 13.854198 ± 1.504579 | 3975.586702 ± 410.558434 | 324.629855 ± 0.000379 | 0.003748 ± 0.001387 | 0.006171 ± 0.000745 | 1.000000 ± 0.000000 |
| LLSA (NoAlign, r=10) | ok | 0.450043 ± 0.019081 | 0.276670 ± 0.005965 | 0.374291 ± 0.009427 | 703800 ± 0 | 1.282801 ± 0.000000 | 0 ± 0 | 16.593073 ± 2.185501 | 6714.461937 ± 1501.336692 | 324.629855 ± 0.000379 | — | — | 2130517015390804.500000 ± 2134480989794697.250000 |
| Nystrom (same rank, r=10) | ok | 0.449033 ± 0.036684 | 0.267878 ± 0.029529 | 0.371749 ± 0.024445 | 699800 ± 0 | 1.275510 ± 0.000000 | 4000 ± 0 | 5.115599 ± 1.916189 | 5084.235968 ± 1910.656983 | 38.097929 ± 0.001649 | — | — | — |
| Nystrom (full anchor, a=20) | ok | 0.504978 ± 0.042560 | 0.316214 ± 0.029923 | 0.414585 ± 0.012352 | 1399600 ± 0 | 2.551020 ± 0.000000 | 8000 ± 0 | 5.163488 ± 0.664206 | 5133.383565 ± 664.370017 | 49.296935 ± 0.000809 | — | — | — |
| DML (c=20/node) | ok | 0.555078 ± 0.022009 | 0.386105 ± 0.009888 | 0.502020 ± 0.009797 | 313600 ± 0 | 0.571592 ± 0.000000 | 400 ± 0 | 2.653211 ± 0.381439 | 280.998831 ± 24.680433 | 46.627614 ± 0.001953 | — | — | — |
