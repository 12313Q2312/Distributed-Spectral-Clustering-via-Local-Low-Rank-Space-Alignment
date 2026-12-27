"""Negative-control & fault-injection regression tests for LLFA V7 two-layer checker.

Verifies that every required corruption class is caught in a disposable temporary directory
without touching committed files, and remains 100% active under `python -O`.
"""
from __future__ import annotations

import csv
from pathlib import Path
import random
import shutil
import tempfile
import unittest

from experiments.llfa_v7.checker import (
    MANIFEST_DIR,
    VerificationFailure,
    load_manifest_gz,
    verify_directory,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
V6_RESULTS = REPO_ROOT / "results" / "llfa_v6"
V6_MANIFEST = MANIFEST_DIR / "v6_manifest.json.gz"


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


if __name__ == "__main__":
    unittest.main()
