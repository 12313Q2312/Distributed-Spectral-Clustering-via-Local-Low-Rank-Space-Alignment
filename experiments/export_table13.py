"""Export AutoSwitch (revised Table 14). Keep legacy Stage 7 filenames."""
import csv
import hashlib
from pathlib import Path
from statistics import mean

if __package__:
    from .paper_metrics import validated_switch_groups
else:
    from paper_metrics import validated_switch_groups

ROOT = Path(__file__).resolve().parents[1] / "results" / "stage7_rebuttal"
SOURCE = ROOT / "stage7_autoswitch_per_seed.csv"


def main():
    raw = SOURCE.read_bytes()
    rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
    groups = validated_switch_groups(rows)
    stats = []
    lines = [
        "# Table 14 · Dual stress (feature_shift, s=0.5)", "",
        f"Source [per-seed CSV]({SOURCE.name}), SHA-256 `{hashlib.sha256(raw).hexdigest()}`.",
        "", "Times are arithmetic means in ms. Savings = 100 × (1 − mean AutoSwitch / mean Always_A). "
        "Negative values indicate extra cost. Empty subsets have no estimate.", "",
        "| Dataset | Subset | n | Always_B | AutoSwitch | Always_A | Savings |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for dataset, group in groups.items():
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
