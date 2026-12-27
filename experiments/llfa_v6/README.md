# LLFA · reconstruction and normalization experiments

These scripts implement additional checks for Local Low-Rank Factor Alignment (LLFA).
The earlier repository calls the method LLSA. It is the same unmodified Variant B for the
primary comparison. The optional alarm-triggered whitening experiment is labelled separately.
The reference implementation in src/ and the historical results have not been changed.
The independent NumPy implementation here is intended for small, inspectable experiments.

From the repository root, in an isolated Python 3.12 environment:

~~~bash
python -m pip install -r experiments/llfa_v6/requirements.txt
python experiments/llfa_v6/run.py --check
python experiments/llfa_v6/run.py --output llfa-new-run
~~~

The first command installs dependencies. The check reads committed CSVs, validates
the comparisons and runs the algebraic tests. The last command writes a fresh
directory, refuses to overwrite an existing one, and recomputes the new experiments.
All inputs are either sklearn built-ins, generated here, or small historical
reference columns in results/llfa_v6. No additional download is required. CPU cost is
several minutes. Timings are not deterministic. Tight archive comparisons in confirm.py
are intended for the pinned stack. Other BLAS implementations can change orientations,
near-degenerate eigenspaces, k-means outcomes or convergence.

## Evidence map

* verify.py reconstructs the energy comparison on three data sets under two
  partitions (real.csv), three synthetic settings (synthetic.csv) and the
  indistinguishable Gaussian pair (example.csv). Seeds 0 to 9 are exploratory.
  pre truncates the anchor block, full uses every retained anchor eigenvalue,
  post truncates the extended approximation. sign adjusts column signs only.
  aux_penalty is an extra comparison using the full anchor projection as a PSD
  lower approximation to W. It is separate from the nested tests.
* fixed.py substitutes exact degrees or a full-data truncated factor on WDBC
  (fixed.csv). The oracle Procrustes column uses unavailable global information
  and does not give a performance upper bound. paired.py extends the fixed
  bandwidth shift to all three data sets (paired.csv). WDBC appears in both.
* sensitivity.py keeps F fixed while varying the degree floor (sensitivity.csv)
  and separately checks a shared reference constructed from the anchor kernel
  (anchor_ref.csv). The column eps3 denotes a deliberate 1e-3 floor. The
  eigenvalue and row normalization floors remain at 1e-12.
* certificates.py computes offline positive-trace brackets and a normalized
  residual bound on 120 configurations (certificates.csv). No verdict is returned
  when the interval overlaps the gain. The residual field is empty if the degree,
  numerical-rank or separation check fails. Both diagnostics use global information.
* validation.py uses fresh randomizations 100 to 119 (validation.csv) with Iris added.
  It includes independent sign correction, a common reference, post-extension
  truncation, a representative baseline (DML), and an adaptation of the
  reconstruction stage of Qiao, Ding and Fan, NeurIPS 2023, Eqs. 9–16.
  The latter uses all clients, shared anchor initialization, ridge 0.01, one local
  gradient step with backtracking per round for 20 rounds, the final local codes
  and averaged dictionary, and the common dense normalized readout. It does
  not implement private variants, adaptive rank selection or k-nearest-neighbour
  postprocessing. fed_slots counts both directions and the final coefficient upload.
  The full comparison therefore does not have a shared traffic budget.
  capped_post and dml use the LLFA two-way scalar ceiling before final label
  delivery, excluding shared preprocessing. The post-extension comparison
  assumes identical local anchor eigensystems. It includes a packed covariance
  upload and a shared projection download. Reserved slots are counted even if
  thresholding drops a direction. guard.csv uses the same 20 seeds on two
  data sets at three shift levels and two bandwidths, with overlap on WDBC.
  It compares always whitening, alarm-triggered whitening and clipping.
  The rule depends only on the reconstructed graph, never on labels.
* resources.py times sequential implementations with shared preprocessing excluded
  (clock.csv), fixes the evaluation set for anchor sweeps (sweep.csv), and runs
  weak and strong scaling (scaling.csv). The latter uses maximum worker time
  plus server time. Neither protocol measures a network deployment.
  The clock grid omits settings with fewer pooled representatives than clusters.
  Timings are descriptive and some host jobs overlapped.
* test_revision.py tests the strict energy bound, bracket inclusions, a finite
  difference gradient, the continuous Gaussian construction and budget identities.
  confirm.py and audit.py reconcile archived and new columns. Counts describe
  repeated randomizations of fixed data sets, not independent data sets.

## Historical columns

The five archive_ CSVs are selected fields from commit
1e375bb73d3108608b355ebdea107acfc2765998. These files remain fixed even in a
new run. The archived USPS and full MNIST measurements are not regenerated here.

| CSV stem | Path relative to results/ or transformation |
|---|---|
| archive_main | stage6_real_datasets_refined.csv, unit bandwidth multiplier |
| archive_bounds | stage8b_tier2/prop3_tight_bounds.csv, adding the revised xi and propagation tests |
| archive_ablation | stage7_rebuttal/stage7_same_factor_main_40seeds.csv joined with stage8_reviewer/whitening.csv |
| archive_shift | supplementary/table13_per_seed.csv |
| archive_mnist | stage9_mnist_colab/per_seed.csv, successful rows |

The diagnostic procedures intentionally form small dense reference matrices. Their
time, memory and access requirements are excluded from distributed estimation costs.
