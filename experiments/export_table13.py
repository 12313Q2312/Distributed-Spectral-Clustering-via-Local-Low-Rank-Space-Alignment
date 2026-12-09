"""Export Table 13 from the archived paired timings without rerunning benchmarks."""
import csv
import hashlib
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "results" / "stage7_rebuttal"
SOURCE = ROOT / "stage7_autoswitch_per_seed.csv"


def main():
    raw = SOURCE.read_bytes()
    rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
    datasets = ("Wine", "Breast Cancer", "Digits", "USPS")
    if len(rows) != 40 or any(r["partition"] != "feature_shift" or float(r["s"]) != 0.5 for r in rows):
        raise ValueError("Expected 40 dual-stress rows")
    stats = []
    lines = [
        "# Table 13 · Dual stress (feature_shift, s=0.5)", "",
        f"Source [per-seed CSV]({SOURCE.name}), SHA-256 `{hashlib.sha256(raw).hexdigest()}`.",
        "", "Times are arithmetic means in ms. Savings = 100 × (1 − mean AutoSwitch / mean Always_A). "
        "Negative values indicate extra cost. Empty subsets have no estimate.", "",
        "| Dataset | Subset | n | Always_B | AutoSwitch | Always_A | Savings |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for dataset in datasets:
        group = [r for r in rows if r["dataset"] == dataset]
        if sorted(int(r["seed"]) for r in group) != list(range(10)):
            raise ValueError(f"Missing or duplicate seeds for {dataset}")
        for r in group:
            alarm = float(r["lam_max_B"]) > 1.01 or float(r["d_min_B"]) <= 0
            expected = float(r["time_B_ms"]) + (float(r["time_A_increment_ms"]) if alarm else 0)
            if int(r["alarm"]) != alarm or abs(float(r["AutoSwitch_time_ms"]) - expected) > 1e-8:
                raise ValueError(f"Invalid switch for {dataset}, seed {r['seed']}")
        for subset, flag in (("all", None), ("alarm", "1"), ("no_alarm", "0")):
            sub = [r for r in group if flag is None or r["alarm"] == flag]
            record = dict(dataset=dataset, subset=subset, n=len(sub),
                          seeds=" ".join(r["seed"] for r in sub))
            cells = []
            for dest, key in (("Always_B_ms", "time_B_ms"), ("AutoSwitch_ms", "AutoSwitch_time_ms"),
                              ("Always_A_ms", "time_A_ms")):
                record[dest] = mean(float(r[key]) for r in sub) if sub else None
                cells.append(f"{record[dest]:.1f}" if sub else "—")
            saving = 100 * (1 - record["AutoSwitch_ms"] / record["Always_A_ms"]) if sub else None
            record["AutoSwitch_saving_vs_Always_A_pct"] = saving
            cells.append(f"{saving:.2f}%" if sub else "—")
            stats.append(record)
            lines.append(f"| {dataset} | {subset} | {len(sub)} | " + " | ".join(cells) + " |")
    with (ROOT / "table13_timings.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(stats)
    (ROOT / "table13_timings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
