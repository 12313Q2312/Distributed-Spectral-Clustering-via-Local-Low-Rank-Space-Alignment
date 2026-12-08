#!/usr/bin/env python3
"""
Unified Reproducibility CLI Entrypoint for:
Distributed Spectral Clustering via Local Low-Rank Space Alignment (LLSA)

Usage Examples:
  1. Fast 15-second mathematical & unit-test verification (recommended first step):
       python reproduce.py --mode verify

  2. Regenerate all publication-grade PDF/PNG figures & numerical ledger from CSVs:
       python reproduce.py --mode figures

  3. Reproduce all synthetic benchmarks (Stages 5a, 5b, 5c, 5d, 5e):
       python reproduce.py --mode synthetic

  4. Reproduce real-world public dataset experiments (Stage 6: Wine, WDBC, Digits, USPS):
       python reproduce.py --mode real

  5. Reproduce reviewer rebuttal & Tier 1/2 upgrades (Stages 7, 8, 8b):
       python reproduce.py --mode review

  6. Full end-to-end reproduction (Stages 1-8b + Paper Figures):
       python reproduce.py --mode all
"""
import argparse
import os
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
    ("Paper Figures & Final Numerical Ledger Generation", ["experiments.generate_paper_figures"]),
]


def run_step(title: str, module_args: list[str], root: Path):
    print("\n" + "=" * 96)
    print(f"[RUNNING] {title}")
    print(f"          Command: {sys.executable} -u -m {' '.join(module_args)}")
    print("=" * 96, flush=True)
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.perf_counter()
    subprocess.run([sys.executable, "-u", "-m", *module_args], cwd=str(root), env=env, check=True)
    dt = time.perf_counter() - t0
    print(f"[PASSED]  {title} ({dt:.1f}s)")


def main():
    parser = argparse.ArgumentParser(
        description="One-command reproduction runner for Distributed Spectral Clustering via LLSA."
    )
    parser.add_argument(
        "--mode",
        choices=["verify", "figures", "synthetic", "real", "review", "all"],
        default="verify",
        help="Execution mode: 'verify' (~20s unit/math checks), 'figures' (~5s from CSVs), "
             "'synthetic' (Stages 5a-5e), 'real' (Stage 6), 'review' (Stages 7, 8, 8b), "
             "or 'all' (complete suite Stages 1-8b + Figures).",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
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
    print(f"ALL STEPS IN MODE '{args.mode}' COMPLETED SUCCESSFULLY IN {total_s:.1f}s.")
    print("#" * 96)


if __name__ == "__main__":
    main()
