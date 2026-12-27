"""Read-only offline archive, schema, formula, and unit-test verifier (`reproduce.py --mode check-v7 --offline`).

IMPORTANT: This command verifies committed CSV archives against immutable manifests and runs
algebraic/anti-leakage/fault-injection unit tests without network access. It is NOT a fresh benchmark rerun.
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from pathlib import Path
import sys
import unittest

from experiments.llfa_v7.checker import MANIFEST_DIR, load_manifest_gz, verify_directory
from experiments.llfa_v7.offline_guard import enforce_offline


def run_check_v7(repo_root: Path, offline: bool = True) -> dict:
    repo_root = Path(repo_root).resolve()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    with enforce_offline(offline):
        # 1. Discover and run all unit, anti-leakage, and negative-guard tests
        loader = unittest.TestLoader()
        suite = loader.discover(start_dir=str(repo_root / "tests"))
        runner = unittest.TextTestRunner(verbosity=2)
        result = runner.run(suite)
        if not result.wasSuccessful():
            raise SystemExit(1)

        # 2. Verify frozen V6 archive (18 CSVs)
        v6_manifest = load_manifest_gz(MANIFEST_DIR / "v6_manifest.json.gz")
        v6_res = verify_directory(repo_root / "results" / "llfa_v6", v6_manifest, suite="v6", mode="archive")
        print(
            f"[PASS] V6 archive audit: {v6_res['tables_checked']} tables, "
            f"{v6_res['rows_checked']} rows, {v6_res['aggregates_checked']} paper aggregates "
            f"(pinned {v6_res['pinned_label']})."
        )

        # 3. Verify V7 committed offline archive if present
        v7_manifest_path = MANIFEST_DIR / "v7_manifest.json.gz"
        v7_res = None
        if v7_manifest_path.exists():
            v7_manifest = load_manifest_gz(v7_manifest_path)
            v7_res = verify_directory(repo_root / "results" / "llfa_v7", v7_manifest, suite="v7", mode="archive")
            print(
                f"[PASS] V7 archive audit: {v7_res['tables_checked']} tables, "
                f"{v7_res['rows_checked']} rows, {v7_res['aggregates_checked']} paper aggregates "
                f"(pinned {v7_res['pinned_label']})."
            )

        print(
            f"[SUMMARY] check-v7 PASSED (offline={offline}): {result.testsRun} unit/guard tests executed. "
            "Note: check-v7 audits committed archives and mathematical invariants; use `--mode paper-v7` for fresh recomputation."
        )
        return {
            "tests_run": result.testsRun,
            "v6_audit": v6_res,
            "v7_audit": v7_res,
        }
