#!/usr/bin/env python3
"""
Unified Reproducibility CLI Entrypoint for:
Distributed Spectral Clustering by Aligning Low-Rank Factors of Local Kernel Matrices (LLFA / historical LLSA)

Current LLFA V7 Manuscript Entrypoints (recommended):
  1. Read-only offline archive, schema, formula & unit-test check (no USPS/MNIST download):
       python reproduce.py --mode check-v7 --offline

  2. Fast offline end-to-end smoke calculation & diagnostic PDF figure:
       python reproduce.py --mode smoke-v7 --offline --output ../llfa-smoke

  3. Full offline recomputation of all built-in paper benchmarks (writes to a fresh directory):
       python reproduce.py --mode paper-v7 --offline --output ../llfa-paper

  4. Rebuild V7 publication vector figures & numerical manifest strictly from a result directory:
       python reproduce.py --mode figures-v7 --input ../llfa-paper --output ../llfa-figures

  5. External & large-scale benchmarks (UCI Seeds, USPS, full 70,000-sample MNIST; cached in --data-dir):
       python reproduce.py --mode large-v7 --data-dir ../llfa-data --output ../llfa-large

Historical LLSA Archive Entrypoints (retained for backward compatibility with commit 1e375bb):
  - `verify`, `figures`, `synthetic`, `real`, `review`, `all`
  Note: Legacy `verify` and `all` cover historical Stages 1-8b only (not V6/V7 or Stage 9)
  and access external USPS mirrors if `data_cache/usps.npz` is absent.
"""
from __future__ import annotations

import argparse
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from pathlib import Path
import subprocess
import sys
import time


STAGES_VERIFY = [
    ("Stage 1: Centralized Spectral Clustering Baseline Sanity Check", ["experiments.stage1_check"]),
    ("Stage 2: Distributed Partition & Baseline Solvers Check", ["experiments.stage2_check"]),
    ("Stage 3: Local Low-Rank Procrustes Alignment Check", ["experiments.stage3_check"]),
    ("Stage 4: O(Nr^2) Dual Graph Laplacian Equivalence (<1e-12) Check", ["experiments.stage4_check"]),
    ("Stage 6: Acceptance Unit Tests (ACC, Zero-Overlap, Exact Distributed Z-Score)", ["experiments.stage6_real_datasets", "--only-tests"]),
    ("Stage 8b: Matrix-Free Clipped LinearOperator Equivalence (<1e-12) & Peak RAM Check", ["experiments.stage8b_tier2_fixes", "--only-tests"]),
]

STAGES_SYNTHETIC = [
    ("Stage 5a: Controlled Synthetic Benchmark", ["experiments.stage5a_benchmark"]),
    ("Stage 5b: Hard Manifolds & Label-Skew Regimes", ["experiments.stage5b_hard_scenarios"]),
    ("Stage 5c: Multi-Node Scalability & Health Diagnostics", ["experiments.stage5c_multinode"]),
    ("Stage 5d: Ten-Thousand-Sample Dual Scalability & Memory Benchmark", ["experiments.stage5d_largescale"]),
    ("Stage 5e: Anchor Sensitivity, Rank, Imbalance & High-Dimensional Manifolds", ["experiments.stage5e_sensitivity_and_highdim"]),
]

STAGES_REAL = [
    ("Stage 6: Real-World Public Datasets (Wine, Breast Cancer, Digits, USPS)", ["experiments.stage6_real_datasets"]),
]

STAGES_REVIEW = [
    ("Stage 7: Paired Ablations, Per-Seed AutoSwitch & Perturbation Diagnostics", ["experiments.stage7_review_rebuttal"]),
    ("Stage 8: Whitening Isolation, Controlled Rank, Fixed-Bandwidth Reference & Bounds", ["experiments.stage8_reviewer_checks"]),
    ("Stage 8b: Matrix-Free Clipped Solver, Tightened Prop 3 Bounds & USPS Nystrom Sweep", ["experiments.stage8b_tier2_fixes"]),
]

STAGES_FIGURES = [
    ("Historical LLSA Paper Figures & Ledger Generation", ["experiments.generate_paper_figures"]),
]


def run_step(title: str, module_args: list[str], root: Path):
    print("\n" + "=" * 96)
    print(f"[RUNNING] {title}")
    print(f"          Command: {sys.executable} -u -m {' '.join(module_args)}")
    print("=" * 96, flush=True)
    env = os.environ.copy()
    for k_env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        env.setdefault(k_env, "1")
    t0 = time.perf_counter()
    subprocess.run([sys.executable, "-u", "-m", *module_args], cwd=str(root), env=env, check=True)
    dt = time.perf_counter() - t0
    print(f"[PASSED]  {title} ({dt:.1f}s)")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Reproducibility runner for LLFA V7 (`check-v7`, `smoke-v7`, `paper-v7`, `figures-v7`, `large-v7`) "
            "and historical LLSA Stages 1-8b (`verify`, `figures`, `synthetic`, `real`, `review`, `all`)."
        )
    )
    parser.add_argument(
        "--mode",
        choices=[
            "check-v7",
            "smoke-v7",
            "paper-v7",
            "figures-v7",
            "large-v7",
            "verify",
            "figures",
            "synthetic",
            "real",
            "review",
            "all",
        ],
        default="check-v7",
        help=(
            "V7 modes: 'check-v7' (read-only offline archive & unit/guard audit), "
            "'smoke-v7' (fast offline calculation + figure), "
            "'paper-v7' (recompute all offline V7 paper tables into --output), "
            "'figures-v7' (export V7 figures & tables strictly from --input into --output), "
            "'large-v7' (external UCI Seeds, USPS & full 70k MNIST benchmarks). "
            "Historical LLSA modes (Stages 1-8b only; 'verify'/'real'/'all' fetch USPS if uncached): "
            "'verify', 'figures', 'synthetic', 'real', 'review', 'all'."
        ),
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Strictly disable all network sockets (default behavior for check-v7/smoke-v7/paper-v7; cache-only for large-v7).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input result directory for 'figures-v7' (required for figures-v7; no silent fallback).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Fresh target directory for 'smoke-v7', 'paper-v7', 'figures-v7', or 'large-v7' (refuses overwrite).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Dataset cache directory for 'large-v7'.",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default="seeds,usps,mnist",
        help="Comma-separated dataset keys for 'large-v7' (default: 'seeds,usps,mnist').",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parent

    if args.mode == "check-v7":
        from experiments.llfa_v7.check_v7 import run_check_v7
        run_check_v7(repo_root=root, offline=True if args.offline else True)
        return

    if args.mode == "smoke-v7":
        if args.output is None:
            parser.error("--mode smoke-v7 requires --output <NEW_DIRECTORY>")
        from experiments.llfa_v7.smoke_v7 import run_smoke_v7
        run_smoke_v7(out_dir=args.output, repo_root=root, offline=True if args.offline else True)
        return

    if args.mode == "paper-v7":
        if args.output is None:
            parser.error("--mode paper-v7 requires --output <NEW_DIRECTORY>")
        from experiments.llfa_v7.paper_v7 import run_paper_v7
        run_paper_v7(out_dir=args.output, repo_root=root, offline=True if args.offline else True)
        return

    if args.mode == "figures-v7":
        if args.input is None or args.output is None:
            parser.error("--mode figures-v7 requires both --input <RESULT_DIR> and --output <NEW_FIG_DIR>")
        from experiments.llfa_v7.figures_v7 import run_figures_v7
        run_figures_v7(input_dir=args.input, output_dir=args.output)
        return

    if args.mode == "large-v7":
        if args.data_dir is None or args.output is None:
            parser.error("--mode large-v7 requires both --data-dir <CACHE_DIR> and --output <NEW_OUTPUT_DIR>")
        from experiments.llfa_v7.large_v7 import run_large_v7
        ds_tuple = tuple(x.strip().lower() for x in args.datasets.split(",") if x.strip())
        run_large_v7(data_dir=args.data_dir, out_dir=args.output, repo_root=root, offline=args.offline, datasets=ds_tuple)
        return

    # Legacy historical LLSA modes (Stages 1-8b)
    plan = []
    if args.mode == "verify":
        plan = STAGES_VERIFY
    elif args.mode == "figures":
        plan = STAGES_FIGURES
    elif args.mode == "synthetic":
        plan = STAGES_SYNTHETIC
    elif args.mode == "real":
        plan = STAGES_REAL
    elif args.mode == "review":
        plan = STAGES_REVIEW
    elif args.mode == "all":
        plan = STAGES_VERIFY + STAGES_SYNTHETIC + STAGES_REAL + STAGES_REVIEW + STAGES_FIGURES

    t_all = time.perf_counter()
    for title, mod_args in plan:
        run_step(title, mod_args, root)

    total_s = time.perf_counter() - t_all
    print("\n" + "#" * 96)
    print(f"ALL HISTORICAL LLSA STEPS IN MODE '{args.mode}' COMPLETED SUCCESSFULLY IN {total_s:.1f}s.")
    print("#" * 96)


if __name__ == "__main__":
    main()
