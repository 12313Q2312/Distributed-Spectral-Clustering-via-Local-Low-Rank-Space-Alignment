"""Cross-check the paper protocol without fixing wall times or a BLAS backend."""
import csv
from pathlib import Path
from statistics import mean
import unittest

from experiments.paper_metrics import stress_ari, two_way, validated_switch_groups

RESULTS = Path(__file__).resolve().parents[1] / "results"


def rows(path):
    with (RESULTS / path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


class PaperReporting(unittest.TestCase):
    def test_table11_and_figure6(self):
        main = [r for r in rows("stage6_real_datasets_refined.csv")
                if r["dataset"] == "usps" and r["partition"] == "random"
                and float(r["sigma_scale"]) == 1]
        def find(prefix):
            return next(r for r in main if r["method"].startswith(prefix))
        self.assertEqual(two_way(find("LLSA(版本B"), down=0, anchors=20), 119395)
        self.assertEqual(two_way(find("Nyström(全锚秩"), down=2000, anchors=20), 213175)
        self.assertEqual([two_way(find(f"DML(c={c}"), down=5*c, anchors=0)
                          for c in (20, 50, 80)], [25715, 64265, 102815])
        sweep = rows("stage8b_tier2/usps_nystrom_sweep.csv")
        self.assertEqual({int(r["a"]): two_way(r) for r in sweep},
                         {20: 119395, 50: 158995, 100: 224995})
        with self.assertRaises(ValueError):
            two_way(dict(sweep[0], total_comm_with_mad="0"))

    def test_figure7_both_regimes(self):
        single = rows("stage7_rebuttal/stage7_single_stress_summary.csv")
        dual = rows("stage7_rebuttal/stage7_autoswitch_per_seed.csv")
        left, right = stress_ari(single[::-1], dual[::-1])
        for actual, expected in (
            (left, [[.927, .617, .921], [.005, .677, .005],
                    [.653, .535, .657], [.577, .559, .593]]),
            (right, [[.103, .329, .329], [.010, .061, .061],
                     [.409, .409, .421], [.340, .395, .401]]),
        ):
            self.assertEqual([[round(value, 3) for value in vector] for vector in actual], expected)

    def test_timing_portability_and_integrity(self):
        for path in ("stage7_rebuttal/stage7_autoswitch_per_seed.csv",
                     "reproduction/autoswitch_rerun.csv"):
            data = rows(path)
            for r in data:
                for k in r:
                    if k.endswith("_ms"):
                        r[k] = str(float(r[k]) * 2.75)
            self.assertEqual(len(validated_switch_groups(data)), 4)
            for k, v in (("AutoSwitch_time_ms", "nan"), ("time_B_ms", "-1"),
                         ("AutoSwitch_ARI", "99"), ("alarm", str(1-int(data[0]["alarm"])))):
                with self.subTest(k=k), self.assertRaises(ValueError):
                    validated_switch_groups([dict(data[0], **{k: v})] + data[1:])
            with self.assertRaises(ValueError):
                validated_switch_groups(data[1:] + [data[1]])

    def test_fixed_initialization_archive(self):
        fixed = rows("reproduction/stage6_fixed_v0.csv")
        main = next(r for r in fixed if r["dataset"] == "usps" and r["partition"] == "random"
                    and float(r["sigma_scale"]) == 1 and r["method"].startswith("LLSA(无对齐"))
        paired = rows("stage7_rebuttal/stage7_same_factor_main_40seeds.csv")
        for metric in ("ACC", "ARI", "NMI"):
            values = [float(r["NoAlign_LLSA_B_" + metric]) for r in paired if r["dataset"] == "USPS"]
            self.assertEqual(len(values), 10)
            self.assertAlmostEqual(float(main[metric + "_mean"]), mean(values), places=3)

    def test_boundary_profiles(self):
        prof = rows("reproduction/boundary_profiles.csv")
        self.assertEqual(len(prof), 50)
        for name, count in (("archive", 4), ("SkylakeX", 1), ("Haswell", 3),
                            ("SkylakeX-pinned", 1), ("Haswell-pinned", 3)):
            sub = [r for r in prof if r["profile"] == name]
            self.assertEqual(sorted(int(r["rep"]) for r in sub), list(range(10)))
            self.assertEqual(sum(float(r["ARI_B"]) < .95 for r in sub), count)
