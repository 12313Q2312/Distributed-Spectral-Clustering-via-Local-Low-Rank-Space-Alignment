"""Regression checks for Tables 13 and 16. No downloads or clustering runs."""
import csv
import hashlib
import json
import math
import shutil
import tempfile
import unittest
from pathlib import Path

from experiments import run_supplementary_simulations as bench

OUT = bench.DEFAULT_OUT


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class SupplementaryArchive(unittest.TestCase):
    def test_integrity_and_round_trip(self):
        metadata = json.loads((OUT / "environment.json").read_text(encoding="utf-8"))
        sha = hashlib.sha256(Path(bench.__file__).read_bytes()).hexdigest()
        self.assertEqual(sha, metadata["script_sha256"])
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)
            for table in (13, 16):
                shutil.copy(OUT / f"table{table}_per_seed.csv", dest)
            bench.summarize(dest)
            for name in ("table13_summary.csv", "table16_summary.csv",
                         "supplementary_simulations_summary.md"):
                self.assertEqual((dest/name).read_text(encoding="utf-8"),
                                 (OUT/name).read_text(encoding="utf-8"))
            path = dest / "table13_per_seed.csv"
            damaged = rows(path)
            damaged[-1] = damaged[0]
            bench.write_csv(path, damaged)
            with self.assertRaisesRegex(ValueError, "duplicated"):
                bench.summarize(dest)

    def test_shift(self):
        data = rows(OUT / "table13_per_seed.csv")
        self.assertEqual(len(data), 60)
        base = {(r["seed"], r["setting"]): r for r in
                rows(OUT.parent / "stage8_reviewer/fixed_bandwidth.csv")}
        for r in data:
            sines = [float(v) for k, v in r.items() if k.startswith("sin_")]
            self.assertEqual(len(sines), 10)
            self.assertTrue(all(0 <= x <= 1 for x in sines))
            self.assertAlmostEqual(max(sines), float(r["M"]))
            self.assertAlmostEqual(sum(sines)/10, float(r["pair_mean"]))
            self.assertLess(float(r["rms_abs_error"]), 1e-11)
            self.assertAlmostEqual(float(r["sigma_inv"]), float(r["s"])*math.sqrt(2*int(r["d"])))
            self.assertAlmostEqual(float(r["delta_ari"]), float(r["llsa_inv"])-float(r["llsa_local"]))
            for method in ("local", "inv"):
                alarm = float(r["lambda_max_"+method]) > 1.01 or float(r["min_degree_"+method]) <= 0
                self.assertEqual(int(r["alarm_"+method]), int(alarm))
            setting = {"IID": "a", "Severe": "b"}.get(r["partition"])
            if setting and r["dataset"] == "Breast Cancer":
                old = base[r["seed"], setting]
                for new_key, old_key in (("sigma_local", "sigma"), ("central_local", "centralized"),
                                         ("llsa_local", "Full_LLSA_B")):
                    self.assertAlmostEqual(float(r[new_key]), float(old[old_key]), places=8)

    def test_angles_against_explicit_feature_space(self):
        """Independently check all ten worker pairs for a fixed synthetic seed."""
        import numpy as np
        from scipy.linalg import subspace_angles
        from threadpoolctl import threadpool_limits

        saved = rows(OUT / "table13_per_seed.csv")
        X, y, A = bench.shift_inputs("Synthetic", 0)
        with threadpool_limits(limits=1):
            for part, eta in bench.PARTITIONS.items():
                row = next(r for r in saved if r["dataset"] == "Synthetic"
                           and r["seed"] == "0" and r["partition"] == part)
                dd, anchors = bench.partition(X, y, A, 0, "Synthetic", eta)
                z = np.vstack([*dd.X_list, anchors])
                gram = bench.gaussian_kernel(z, z, float(row["sigma_inv"]))
                vals, vecs = np.linalg.eigh(gram)
                T = vecs * np.sqrt(np.maximum(vals, 0.))
                bases = []
                start = 0
                for block in dd.X_list:
                    stop = start + len(block)
                    augmented = np.vstack((T[start:stop], T[-len(anchors):]))
                    _, _, vt = np.linalg.svd(augmented, full_matrices=False)
                    bases.append(vt[:int(row["r"])].T)
                    start = stop
                for j, right in enumerate(bases):
                    for i, left in enumerate(bases[:j]):
                        sine = np.sin(subspace_angles(left, right)).max()
                        self.assertAlmostEqual(sine, float(row[f"sin_{i}_{j}"]), places=8)

    def test_anchors(self):
        data = rows(OUT / "table16_per_seed.csv")
        self.assertEqual(len(data), 150)
        base = {(r["dataset"], r["seed"]): r for r in
                rows(OUT.parent / "stage7_rebuttal/stage7_same_factor_main_40seeds.csv")}
        for r in data:
            self.assertTrue(0 <= float(r["K_XA"]) <= 1)
            self.assertGreater(float(r["gamma_min"]), 0)
            self.assertGreaterEqual(float(r["kappa_max"]), 1)
            alarm = float(r["lambda_max"]) > 1.01 or float(r["min_degree"]) <= 0
            self.assertEqual(int(r["alarm"]), int(alarm))
            if r["dataset"] != "3-Cluster" and r["generator"] == "held_out":
                old = base[r["dataset"], r["seed"]]
                for metric in ("ACC", "ARI", "NMI"):
                    self.assertAlmostEqual(float(r[metric]), float(old["LLSA_B_full_"+metric]), places=8)


if __name__ == "__main__":
    unittest.main()
