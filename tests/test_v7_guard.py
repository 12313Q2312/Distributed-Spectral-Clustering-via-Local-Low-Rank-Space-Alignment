"""Negative-control & fault-injection regression tests for LLFA V7 two-layer checker.

Verifies that every required corruption class is caught in a disposable temporary directory
without touching committed files, and remains 100% active under `python -O`.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import random
import shutil
import ssl
import tempfile
import unittest
from unittest import mock

import pandas as pd

from experiments.llfa_v7.checker import (
    MANIFEST_DIR,
    VerificationFailure,
    load_manifest_gz,
    verify_directory,
)
from experiments.llfa_v7.large_v7 import (
    EXIT_NETWORK_OR_DOWNLOAD,
    LargeBenchmarkError,
    _build_verified_ssl_context,
    run_large_v7,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
V6_RESULTS = REPO_ROOT / "results" / "llfa_v6"
V7_RESULTS = REPO_ROOT / "results" / "llfa_v7"
V6_MANIFEST = MANIFEST_DIR / "v6_manifest.json.gz"
V7_MANIFEST = MANIFEST_DIR / "v7_manifest.json.gz"


def _copy_v6(tmp_dir: Path) -> Path:
    dest = tmp_dir / "llfa_v6"
    dest.mkdir(parents=True, exist_ok=True)
    for p in V6_RESULTS.glob("*.csv"):
        shutil.copyfile(p, dest / p.name)
    return dest


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rd = csv.DictReader(handle)
        return list(rd.fieldnames or []), list(rd)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        wr = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


class V7AntiTamperGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = load_manifest_gz(V6_MANIFEST)
        cls.v7_manifest = load_manifest_gz(V7_MANIFEST)

    def test_01_pristine_archive_and_row_shuffle_invariance(self):
        """Pristine archive passes archive mode; shuffling row order passes rerun mode."""
        res = verify_directory(V6_RESULTS, self.manifest, suite="v6", mode="archive")
        self.assertEqual(res["tables_checked"], 18)

        with tempfile.TemporaryDirectory() as tmp:
            d = _copy_v6(Path(tmp))
            cols, rows = _read_csv(d / "validation.csv")
            rng = random.Random(20261227)
            rng.shuffle(rows)
            _write_csv(d / "validation.csv", cols, rows)
            # Archive byte SHA must reject row permutation, while rerun logical key check must accept it
            with self.assertRaises(VerificationFailure):
                verify_directory(d, self.manifest, suite="v6", mode="archive")
            res_rerun = verify_directory(d, self.manifest, suite="v6", mode="rerun")
            self.assertEqual(res_rerun["rows_checked"], res["rows_checked"])

    def test_02_handoff_regression_wine_random_100_fed_mutation(self):
        """Regression test for the critical V6 gap: Wine / random / 100 / fed -> -0.35 MUST fail."""
        with tempfile.TemporaryDirectory() as tmp:
            d = _copy_v6(Path(tmp))
            cols, rows = _read_csv(d / "validation.csv")
            mutated = 0
            for r in rows:
                if (r["dataset"], r["mode"], r["seed"]) == ("Wine", "random", "100"):
                    self.assertNotEqual(r["fed"], "-0.35")
                    r["fed"] = "-0.35"
                    mutated += 1
            self.assertEqual(mutated, 1)
            _write_csv(d / "validation.csv", cols, rows)
            for mode in ("archive", "rerun"):
                with self.assertRaises(VerificationFailure) as ctx:
                    verify_directory(d, self.manifest, suite="v6", mode=mode)
                joined = "\n".join(ctx.exception.errors)
                self.assertIn("validation.csv", joined)
                self.assertIn("Wine|100|random", joined)
                self.assertIn("col=fed", joined)
                self.assertIn("-0.35", joined)

    def test_03_arbitrary_single_ari_mutation_in_other_table(self):
        """Changing any arbitrary single ARI cell (not just Wine/100/fed) is caught with table/key/col."""
        with tempfile.TemporaryDirectory() as tmp:
            d = _copy_v6(Path(tmp))
            cols, rows = _read_csv(d / "real.csv")
            rows[17]["post"] = f"{float(rows[17]['post']) - 0.0123:.10f}"
            _write_csv(d / "real.csv", cols, rows)
            with self.assertRaises(VerificationFailure) as ctx:
                verify_directory(d, self.manifest, suite="v6", mode="rerun")
            joined = "\n".join(ctx.exception.errors)
            self.assertIn("real.csv", joined)
            self.assertIn("col=post", joined)

    def test_04_delete_row_duplicate_row_and_swap_seed_or_dataset(self):
        """Deleting a row, duplicating a row, or altering a dataset/seed key all fail."""
        with tempfile.TemporaryDirectory() as tmp:
            # Delete row
            d1 = _copy_v6(Path(tmp) / "del")
            cols, rows = _read_csv(d1 / "sweep.csv")
            _write_csv(d1 / "sweep.csv", cols, rows[:-1])
            with self.assertRaises(VerificationFailure) as ctx1:
                verify_directory(d1, self.manifest, suite="v6", mode="rerun")
            self.assertIn("sweep.csv", "\n".join(ctx1.exception.errors))

            # Duplicate row
            d2 = _copy_v6(Path(tmp) / "dup")
            cols, rows = _read_csv(d2 / "sweep.csv")
            rows[-1] = dict(rows[0])
            _write_csv(d2 / "sweep.csv", cols, rows)
            with self.assertRaises(VerificationFailure) as ctx2:
                verify_directory(d2, self.manifest, suite="v6", mode="rerun")
            self.assertIn("duplicate primary key", "\n".join(ctx2.exception.errors))

            # Swap dataset or seed
            d3 = _copy_v6(Path(tmp) / "swap")
            cols, rows = _read_csv(d3 / "anchor_ref.csv")
            rows[0]["seed"] = "999"
            _write_csv(d3 / "anchor_ref.csv", cols, rows)
            with self.assertRaises(VerificationFailure) as ctx3:
                verify_directory(d3, self.manifest, suite="v6", mode="rerun")
            self.assertIn("unexpected primary key", "\n".join(ctx3.exception.errors))

    def test_05_nan_inf_injection_and_nullable_residual_preservation(self):
        """Injecting NaN/Inf fails, and replacing legitimate missing residual NaN with 0 also fails."""
        with tempfile.TemporaryDirectory() as tmp:
            # NaN in non-nullable column
            d1 = _copy_v6(Path(tmp) / "nan")
            cols, rows = _read_csv(d1 / "guard.csv")
            rows[3]["base"] = "nan"
            _write_csv(d1 / "guard.csv", cols, rows)
            with self.assertRaises(VerificationFailure) as ctx1:
                verify_directory(d1, self.manifest, suite="v6", mode="rerun")
            self.assertIn("unexpected NaN", "\n".join(ctx1.exception.errors))

            # Inf in resource column
            d2 = _copy_v6(Path(tmp) / "inf")
            cols, rows = _read_csv(d2 / "clock.csv")
            rows[0]["ms"] = "inf"
            _write_csv(d2 / "clock.csv", cols, rows)
            with self.assertRaises(VerificationFailure) as ctx2:
                verify_directory(d2, self.manifest, suite="v6", mode="rerun")
            self.assertIn("non-finite Inf", "\n".join(ctx2.exception.errors))

            # Replace legitimate missing residual NaN with 0.0
            d3 = _copy_v6(Path(tmp) / "res0")
            cols, rows = _read_csv(d3 / "certificates.csv")
            missing_row = next(r for r in rows if r["residual"].strip() == "")
            missing_row["residual"] = "0.0"
            _write_csv(d3 / "certificates.csv", cols, rows)
            with self.assertRaises(VerificationFailure) as ctx3:
                verify_directory(d3, self.manifest, suite="v6", mode="rerun")
            self.assertIn("col=residual", "\n".join(ctx3.exception.errors))

    def test_06_column_shift_and_formula_tampering(self):
        """Shifted columns, broken abstention verdicts, and broken communication formulas all fail."""
        with tempfile.TemporaryDirectory() as tmp:
            # Shifted / wrong column count on one line
            d1 = _copy_v6(Path(tmp) / "shift")
            p1 = d1 / "example.csv"
            lines = p1.read_text(encoding="utf-8").splitlines()
            lines[2] = lines[2] + ",extra_cell"
            p1.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(VerificationFailure) as ctx1:
                verify_directory(d1, self.manifest, suite="v6", mode="rerun")
            self.assertIn("<row_width>", "\n".join(ctx1.exception.errors))

            # Break abstention verdict on unresolved Wine seed 116 (force verdict2 from 0 to 1)
            d2 = _copy_v6(Path(tmp) / "abst")
            cols, rows = _read_csv(d2 / "validation.csv")
            w116 = next(r for r in rows if (r["dataset"], r["mode"], r["seed"]) == ("Wine", "random", "116"))
            self.assertEqual(w116["verdict2"], "0")
            w116["verdict2"] = "1"
            _write_csv(d2 / "validation.csv", cols, rows)
            with self.assertRaises(VerificationFailure) as ctx2:
                verify_directory(d2, self.manifest, suite="v6", mode="rerun")
            self.assertIn("abstention/verdict formula mismatch", "\n".join(ctx2.exception.errors))

            # Break communication budget formula
            d3 = _copy_v6(Path(tmp) / "comm")
            cols, rows = _read_csv(d3 / "scaling.csv")
            rows[0]["slots"] = str(int(rows[0]["slots"]) + 8)
            _write_csv(d3 / "scaling.csv", cols, rows)
            with self.assertRaises(VerificationFailure) as ctx3:
                verify_directory(d3, self.manifest, suite="v6", mode="rerun")
            self.assertIn("expected 4N+93m", "\n".join(ctx3.exception.errors))

    def test_07_lanczos_placeholder_rejection(self):
        """Injecting placeholder lanczos_w_products=0 into any V7 nuclear audit table MUST fail."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "v7_sub"
            d.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(V7_RESULTS / "alt_shift_randproj_120.csv", d / "alt_shift_randproj_120.csv")
            # Pristine single-table rerun verification passes
            ok_res = verify_directory(
                d,
                self.v7_manifest,
                suite="v7",
                mode="rerun",
                include_files={"alt_shift_randproj_120.csv"},
            )
            self.assertEqual(ok_res["rows_checked"], 120)

            # Mutate lanczos_w_products to placeholder 0
            cols, rows = _read_csv(d / "alt_shift_randproj_120.csv")
            rows[0]["lanczos_w_products"] = "0"
            _write_csv(d / "alt_shift_randproj_120.csv", cols, rows)
            with self.assertRaises(VerificationFailure) as ctx:
                verify_directory(
                    d,
                    self.v7_manifest,
                    suite="v7",
                    mode="rerun",
                    include_files={"alt_shift_randproj_120.csv"},
                )
            joined = "\n".join(ctx.exception.errors)
            self.assertIn("alt_shift_randproj_120.csv", joined)
            self.assertIn("lanczos_w_products", joined)

    def test_08_large_v7_strict_ssl_and_partial_dataset_isolation(self):
        """SSL verification stays CERT_REQUIRED, and one dataset's download failure does not block others."""
        ssl_ctx = _build_verified_ssl_context()
        self.assertEqual(ssl_ctx.verify_mode, ssl.CERT_REQUIRED)
        self.assertTrue(ssl_ctx.check_hostname)

        ref_seeds_df = pd.read_csv(V7_RESULTS / "large_uci_seeds_120.csv")
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            out_dir = Path(tmp) / "large_out"
            with (
                mock.patch(
                    "experiments.llfa_v7.large_v7.load_or_fetch_uci_seeds",
                    side_effect=LargeBenchmarkError(
                        "Simulated SSL EOF on UCI Seeds",
                        EXIT_NETWORK_OR_DOWNLOAD,
                        ["large_uci_seeds_120.csv"],
                        recovery="Retry --datasets seeds",
                    ),
                ),
                mock.patch(
                    "experiments.llfa_v7.large_v7.load_or_fetch_usps",
                    return_value=(None, None, {"source": "mock_cache", "sha256": "0" * 64}),
                ),
                mock.patch(
                    "experiments.llfa_v7.large_v7._run_large_scale_dataset",
                    return_value=pd.read_csv(V7_RESULTS / "large_usps_10seeds.csv"),
                ),
            ):
                with self.assertRaises(SystemExit) as cm:
                    run_large_v7(
                        data_dir=cache_dir,
                        out_dir=out_dir,
                        repo_root=REPO_ROOT,
                        offline=False,
                        datasets=("seeds", "usps"),
                    )
                self.assertEqual(cm.exception.code, EXIT_NETWORK_OR_DOWNLOAD)

            self.assertFalse((out_dir / "large_uci_seeds_120.csv").exists())
            self.assertTrue((out_dir / "large_usps_10seeds.csv").exists())
            rep = json.loads((out_dir / "PARTIAL_OR_FAILED_MANIFEST.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["status"], "PARTIAL_INCOMPLETE")
            self.assertEqual(rep["completed_datasets"], ["usps"])
            self.assertIn("seeds", rep["incomplete_datasets"])
            self.assertEqual(rep["baseline_verification"]["rows_checked"], 120)
            self.assertEqual(len(ref_seeds_df), 120)

    def test_09_large_v7_baseline_tamper_detection(self):
        """large-v7 baseline verification rejects any tampered ARI cell in large-scale CSVs."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "large_check"
            d.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(V7_RESULTS / "large_usps_10seeds.csv", d / "large_usps_10seeds.csv")
            cols, rows = _read_csv(d / "large_usps_10seeds.csv")
            rows[5]["ARI"] = f"{float(rows[5]['ARI']) - 0.025:.10f}"
            _write_csv(d / "large_usps_10seeds.csv", cols, rows)
            with self.assertRaises(VerificationFailure) as ctx:
                verify_directory(
                    d,
                    self.v7_manifest,
                    suite="v7",
                    mode="rerun",
                    include_files={"large_usps_10seeds.csv"},
                )
            joined = "\n".join(ctx.exception.errors)
            self.assertIn("large_usps_10seeds.csv", joined)
            self.assertIn("col=ARI", joined)


if __name__ == "__main__":
    unittest.main()
