"""Shared reporting calculations for Tables 11 and 14 and Figures 6 and 7."""
from math import isclose, isfinite
from statistics import mean

DATASETS = ("Wine", "Breast Cancer", "Digits", "USPS")


def two_way(row, *, down=None, anchors=None):
    """USPS distributed scalars, including one bandwidth reply per worker.

    Stage 8b already includes anchor unicasts but omits bandwidth replies.
    Stage 6 records only the two uploads and needs explicit downstream costs.
    """
    m = int(row["m"])
    if down is None and anchors is None:
        down = int(row["main_download_scalars"])
        anchors = int(row["a"])
    if down is None or anchors is None:
        raise ValueError("Specify both downstream terms for Stage 6")
    total = (int(row["init_upload_scalars"]) + int(row["main_upload_scalars"])
             + down + m * anchors * int(row["d"]))
    if "total_comm_with_mad" in row and total != int(row["total_comm_with_mad"]):
        raise ValueError("Stage 8b communication terms do not sum to the archived total")
    return total + m


def validated_switch_groups(rows):
    """Validate the actual switch and time identities without assuming a CPU speed."""
    groups = {ds: [] for ds in DATASETS}
    for r in rows:
        ds = r["dataset"]
        if ds not in groups or r["partition"] != "feature_shift" or float(r["s"]) != 0.5:
            raise ValueError("Unexpected dual-stress protocol")
        tag = f"{ds}, seed {r['seed']}"
        lam, degree, base, clip, server, extra, auto = (
            float(r[key]) for key in ("lam_max_B", "d_min_B", "time_B_ms", "time_A_ms",
                                     "time_A_server_ms", "time_A_increment_ms", "AutoSwitch_time_ms"))
        if not all(map(isfinite, (lam, degree, base, clip, server, extra, auto))):
            raise ValueError(f"Non-finite diagnostics or timing for {tag}")
        if min(base, clip, auto) <= 0 or not 0 <= server <= clip or extra < 0:
            raise ValueError(f"Invalid times for {tag}")
        alarm = lam > 1.01 or degree <= 0
        if (r["alarm"] != str(int(alarm))
                or not isclose(extra, server if alarm else 0, abs_tol=1e-8)
                or not isclose(auto, base + extra, abs_tol=1e-8)):
            raise ValueError(f"Invalid switch for {tag}")
        chosen = "A_clip" if alarm else "B"
        for metric in ("ACC", "ARI", "NMI"):
            value = float(r["AutoSwitch_" + metric])
            if not isfinite(value) or not isclose(value, float(r[chosen + "_" + metric]), abs_tol=1e-12):
                raise ValueError(f"Invalid switched {metric} for {tag}")
        groups[ds].append(r)
    for ds, group in groups.items():
        if sorted(int(r["seed"]) for r in group) != list(range(10)):
            raise ValueError(f"Missing or duplicate seeds for {ds}")
    return groups


def stress_ari(single, dual):
    """Return the four dataset rows for each panel of Figure 7."""
    groups = validated_switch_groups(dual)
    left, right = [], []
    for ds, group in groups.items():
        key = ds.lower().replace(" ", "_")
        regime = "random_s0.5" if ds == "Breast Cancer" else "feature_shift_s1.0"
        values = []
        for method in ("Centralized", "LLSA_B", "DML"):
            matches = [r for r in single if r["dataset"] == key and r["regime"] == regime
                       and r["method"] == method]
            if len(matches) != 1:
                raise ValueError(f"Expected one row for {ds}, {regime}, {method}")
            values.append(float(matches[0]["ARI_mean"]))
        left.append(values)
        right.append([mean(float(r[k]) for r in group)
                      for k in ("B_ARI", "AutoSwitch_ARI", "A_clip_ARI")])
    return left, right
