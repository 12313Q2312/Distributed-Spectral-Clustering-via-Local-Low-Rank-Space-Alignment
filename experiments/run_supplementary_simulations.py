"""Regenerate the shift and anchor benchmarks for manuscript Tables 13 and 16.

Run from the repository root with python -m experiments.run_supplementary_simulations.
This is a new, fully specified experiment series. It does not infer missing runs
from the rounded values in an earlier draft. No other stage is executed.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import scipy
import sklearn
from scipy.spatial.distance import pdist
from scipy.stats import qmc
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from experiments import stage5a_benchmark as stage5a
from experiments.stage7_review_rebuttal import real_case, real_spec
from src.baselines import centralized_sc
from src.data import make_gaussian_blobs, sample_anchors, split_data
from src.kernels import estimate_global_sigma, gaussian_kernel
from src.metrics import clustering_scores
from src.proposed import proposed_sc
from src.real_data import distributed_zscore_standardize, split_feature_shift

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "supplementary"
SEEDS = range(10)
PARTITIONS = {"IID": None, "Moderate": 1.0, "Severe": 0.35}
SHIFT = {"Synthetic": (900, 6, 3, .5), "Breast Cancer": (565, 30, 2, 1.)}
ANCHORS = {"3-Cluster": (180, 2, 3, 2), "Digits": (1777, 64, 10, 5),
           "USPS": (9278, 256, 10, 5)}
PANEL_A = ("held_out", "gaussian_shrunk", "sobol_box", "noisy_centroids")
PANEL_B = {"3-Cluster": (), "Digits": ("gaussian_full",),
           "USPS": ("gaussian_diagonal", "gaussian_full")}


def digest(array):
    # Hash is for verifying paired inputs, not intended to protect privacy.
    x = np.ascontiguousarray(array)
    return hashlib.sha256(x.tobytes()).hexdigest()


def shift_inputs(name, seed):
    """Return raw private observations and the same anchor set for all partitions."""
    n, d, k, _ = SHIFT[name]
    if name == "Synthetic":
        rng = np.random.default_rng(2026 + seed)
        centers = np.array([-2., 0., 2.])[:, None] * np.ones((1, d))
        X, y, _ = make_gaussian_blobs(n, k, d, cluster_std=1., centers=centers, rng=rng)
        pool, labels, _ = make_gaussian_blobs(300, k, d, cluster_std=1., centers=centers, rng=rng)
        A, _ = sample_anchors(pool, labels, 2*k, mode="random", rng=rng)
        return X, y, A
    spec = real_spec("breast_cancer")
    idx = np.sort(np.random.default_rng(seed).choice(len(spec.X), 2*k, replace=False))
    keep = np.ones(len(spec.X), dtype=bool)
    keep[idx] = False
    return spec.X[keep], spec.y[keep], spec.X[idx]


def partition(X, y, A, seed, name, eta):
    # Replay the holdout draw to match the Stage 7 partition stream on WDBC.
    rng = np.random.default_rng(seed)
    if name == "Breast Cancer":
        rng.choice(len(X) + len(A), len(A), replace=False)
    if eta is None:
        dd = split_data(X, y, 5, mode="balanced", rng=rng)
    else:
        dd = split_feature_shift(X, y, 5, noise_std=eta, rng=rng)
    dd.X_list, anchors, _ = distributed_zscore_standardize(dd.X_list, A)
    return dd, anchors


def rms_bandwidth(blocks, scale):
    n = sum(map(len, blocks))
    mu = sum(x.sum(axis=0) for x in blocks) / n
    moment = sum(np.square(x).sum() for x in blocks) / n
    return scale * math.sqrt(2 * (moment - mu @ mu))


def pairwise_sines(blocks, anchors, sigma, fit):
    """Offline only. Compute V_i^T V_j via cross-kernels on augmented blocks.

    If Phi_i = U_i sqrt(Lambda_i), the feature-space basis is
    V_i = T_i^T Phi_i Lambda_i^{-1}. Undo alignment before stacking the
    private and anchor rows. No separate eigensolve or basis matching is needed.
    """
    z, coeff = [], []
    for i, x in enumerate(blocks):
        vals = fit["local_vals"][i]
        if vals[-1] <= np.finfo(float).eps * vals[0]:
            raise ValueError("Rank-deficient local eigenspace")
        P = fit["aligned_X_list"][i] @ fit["Q_list"][i].T
        phi = np.vstack((P, fit["raw_A_list"][i]))
        z.append(np.vstack((x, anchors)))
        coeff.append(phi / vals)
    result = {}
    for i, j in combinations(range(len(blocks)), 2):
        overlap = coeff[i].T @ gaussian_kernel(z[i], z[j], sigma) @ coeff[j]
        cos_min = np.linalg.svd(overlap, compute_uv=False)[-1]
        if cos_min > 1 + 1e-7:
            raise ValueError("Inconsistent cross-Gram matrix")
        result[f"sin_{i}_{j}"] = math.sqrt(max(0., 1 - cos_min**2))
    return result


def llsa(dd, A, sigma, k, seed):
    # Warnings for small singular-value ratios are separate from the spectral alarm.
    return proposed_sc(dd, k, A, sigma, r=k, version="B", seed=seed,
                       n_init=20, gamma_ratio_warn=0.)


def shift_rows():
    for name, (n, d, k, scale) in SHIFT.items():
        for seed in SEEDS:
            print(f"[13] {name}, seed {seed}", flush=True)
            X, y, A = shift_inputs(name, seed)
            # Independent distance check includes diagonal pairs in the denominator.
            for regime, eta in PARTITIONS.items():
                dd, a = partition(X, y, A, seed, name, eta)
                local, _ = estimate_global_sigma(dd.X_list, scale, weighted=True)
                inv = rms_bandwidth(dd.X_list, scale)
                direct = scale * math.sqrt(2 * pdist(dd.X_global_order, "sqeuclidean").sum() / n**2)
                np.testing.assert_allclose(inv, [direct, scale * math.sqrt(2*d)], rtol=0, atol=1e-11)
                row = dict(dataset=name, seed=seed, partition=regime, eta=eta, N=n, d=d,
                           k=k, r=k, m=dd.m, a=len(a), s=scale, sigma_local=local,
                           sigma_inv=inv, rms_abs_error=abs(inv-direct),
                           private_sha256=digest(X), anchors_sha256=digest(A),
                           split_sha256=digest(np.concatenate(dd.idx_list).astype("<i8")))
                for key, sigma in (("local", local), ("inv", inv)):
                    cent = centralized_sc(dd, k, sigma, seed=seed)
                    fit = llsa(dd, a, sigma, k, seed)
                    row[f"lambda_max_{key}"] = fit["lam_max"]
                    row[f"min_degree_{key}"] = fit["d_min"]
                    row[f"alarm_{key}"] = int(fit["lam_max"] > 1.01 or fit["d_min"] <= 0)
                    for method, result in (("central", cent), ("llsa", fit)):
                        row[f"{method}_{key}"] = adjusted_rand_score(dd.y_global_order, result["labels"])
                pairs = pairwise_sines(dd.X_list, a, inv, fit)
                row.update(delta_ari=row["llsa_inv"] - row["llsa_local"],
                           M=max(pairs.values()), pair_mean=mean(pairs.values()), **pairs)
                yield row


def anchor_sets(blocks, reference, seed, dataset):
    """Each alternative uses only summaries of private blocks. No class labels."""
    yield "held_out", reference
    a, d = reference.shape
    n = sum(map(len, blocks))
    mu = sum(x.sum(axis=0) for x in blocks) / n
    var = np.maximum(sum(np.square(x).sum(axis=0) for x in blocks) / n - mu**2, 0.)
    noise = np.random.default_rng(20000 + seed).standard_normal((a, d))
    yield "gaussian_shrunk", mu + .5 * np.sqrt(var) * noise
    lo = np.min([x.min(axis=0) for x in blocks], axis=0)
    hi = np.max([x.max(axis=0) for x in blocks], axis=0)
    unit = qmc.Sobol(d, scramble=True, seed=30000 + seed).random_base2(math.ceil(math.log2(a)))
    yield "sobol_box", lo + unit[:a] * (hi - lo)

    m = len(blocks)
    if a % m:
        raise ValueError("The paired protocol uses equal centroid counts per worker")
    centroids = []
    for i, x in enumerate(blocks):
        model = KMeans(n_clusters=a//m, n_init=20, random_state=40000 + 10*seed + i)
        centers = model.fit(x).cluster_centers_
        perturb = np.random.default_rng(50000 + 10*seed + i).standard_normal(centers.shape)
        centroids.append(centers + .5 * math.sqrt(var.mean()) * perturb)
    yield "noisy_centroids", np.vstack(centroids)

    if "gaussian_diagonal" in PANEL_B[dataset]:
        yield "gaussian_diagonal", mu + np.sqrt(var) * noise
    if "gaussian_full" in PANEL_B[dataset]:
        cov = sum(x.T @ x for x in blocks) / n - np.outer(mu, mu)
        vals, vecs = np.linalg.eigh((cov + cov.T) / 2)
        # Symmetric PSD square root with a common standard-normal draw.
        root = (vecs * np.sqrt(np.maximum(vals, 0.))) @ vecs.T
        yield "gaussian_full", mu + noise @ root


def anchor_rows():
    for name, (n, d, k, m) in ANCHORS.items():
        for seed in SEEDS:
            print(f"[16] {name}, seed {seed}", flush=True)
            if name == "3-Cluster":
                dd, A, _, sigma = stage5a.make_case(seed, "random", 1.)
            else:
                dd, A, sigma = real_case(name.lower(), seed, "random", 1., k)
            if dd.m != m or dd.X_global_order.shape != (n, d) or A.shape != (2*k, d):
                raise ValueError("Unexpected input dimensions")
            split_id = digest(dd.X_global_order)
            for mode, alt in anchor_sets(dd.X_list, A, seed, name):
                fit = llsa(dd, alt, sigma, k, seed)
                spectra = [g for g in fit["Gamma_list"] if g is not None]
                scores = clustering_scores(dd.y_global_order, fit["labels"])
                similarity = sum(gaussian_kernel(x, alt, sigma).sum() for x in dd.X_list)
                yield dict(dataset=name, seed=seed, generator=mode, N=n, d=d, k=k, r=k, m=m,
                           a=len(alt), s=1., sigma=sigma, **scores,
                           gamma_min=min(g[-1] for g in spectra),
                           kappa_max=max(g[0]/g[-1] for g in spectra),
                           K_XA=similarity/(n*len(alt)), lambda_max=fit["lam_max"],
                           min_degree=fit["d_min"],
                           alarm=int(fit["lam_max"] > 1.01 or fit["d_min"] <= 0),
                           private_blocks_sha256=split_id, anchors_sha256=digest(alt))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def stats(rows, columns):
    out = {}
    for k in columns:
        vals = [float(row[k]) for row in rows]
        if not all(map(math.isfinite, vals)):
            raise ValueError(f"Nonfinite {k}")
        out[k+"_mean"], out[k+"_sd"] = mean(vals), stdev(vals)
    return out


def check_cases(rows, designs, field, common):
    expected = {(name, str(seed), level) for name, levels in designs.items()
                for seed in SEEDS for level in levels}
    keys = {(r["dataset"], r["seed"], r[field]) for r in rows}
    if expected != keys or len(rows) != len(keys):
        raise ValueError(f"Missing, duplicated or unknown {field} rows")
    for name in designs:
        for seed in SEEDS:
            cases = [r for r in rows if r["dataset"] == name and r["seed"] == str(seed)]
            if len({tuple(r[c] for c in common) for r in cases}) != 1:
                raise ValueError(f"Unpaired inputs for {name}, seed {seed}")


def summarize(out):
    shifts = read_csv(out / "table13_per_seed.csv")
    anchors = read_csv(out / "table16_per_seed.csv")
    check_cases(shifts, {name: PARTITIONS for name in SHIFT}, "partition",
                ("private_sha256", "anchors_sha256"))
    check_cases(anchors, {name: PANEL_A + PANEL_B[name] for name in ANCHORS},
                "generator", ("private_blocks_sha256", "sigma"))
    srows, arows = [], []
    for name in SHIFT:
        for part in PARTITIONS:
            cases = [r for r in shifts if r["dataset"] == name and r["partition"] == part]
            values = stats(cases, ("sigma_local", "sigma_inv", "M", "pair_mean", "central_local",
                                   "central_inv", "llsa_local", "llsa_inv", "delta_ari"))
            srows.append(dict(dataset=name, partition=part, seeds=len(cases),
                              alarms_local=sum(int(r["alarm_local"]) for r in cases),
                              alarms_inv=sum(int(r["alarm_inv"]) for r in cases), **values))
    for panel, modes in (("a", {n: PANEL_A for n in ANCHORS}), ("b", PANEL_B)):
        for name, generators in modes.items():
            for mode in generators:
                cases = [r for r in anchors if r["dataset"] == name and r["generator"] == mode]
                values = stats(cases, ("ACC", "ARI", "NMI", "gamma_min", "kappa_max",
                                       "K_XA", "lambda_max", "min_degree"))
                arows.append(dict(panel=panel, dataset=name, generator=mode, seeds=len(cases),
                                  alarms=sum(int(r["alarm"]) for r in cases), **values))
    write_csv(out / "table13_summary.csv", srows)
    write_csv(out / "table16_summary.csv", arows)

    def pm(row, field, digits=3):
        return f"{row[field+'_mean']:.{digits}f} ± {row[field+'_sd']:.{digits}f}"

    lines = [
        "# Supplementary shift and anchor benchmarks",
        "",
        "These are replacement runs for the revised manuscript. Seeds 0–9 use sample SD (ddof=1).",
        "The original supplementary generator and logs were absent from the prior archive.",
        "",
        "## Table 13. Partition and bandwidth",
        "",
        "The synthetic data have 300 private samples per component in six dimensions. "
        "Centers are −2, 0 and 2 times the all-ones vector. Covariances are identity. "
        "Six anchors come from a separate balanced pool of 300. N=900, m=5, k=r=3, s=0.5.",
        "Breast Cancer has N=565, d=30, m=5, k=r=2, a=4, s=1. "
        "Both datasets use private population z-scores and fixed anchor and evaluation sets within each seed.",
        "Moderate and severe shifts sort standardized PC1 scores plus Gaussian noise (SD 1 and 0.35). "
        "Arrows compare weighted within-worker mean distance with global RMS distance. "
        "M is the maximum pairwise sine distance at the RMS bandwidth. The pair mean includes all ten pairs.",
        "",
        "Alarms count seeds under local → RMS bandwidth. No trial is excluded or switched to clipping.",
        "",
        "| Dataset | Split | Local σ | RMS σ | M | Pair mean | Central ARI | LLSA B ARI | Paired Δ | Alarms |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in srows:
        lines.append(f"| {r['dataset']} | {r['partition']} | {pm(r,'sigma_local',4)} | "
                     f"{pm(r,'sigma_inv',4)} | {pm(r,'M')} | {r['pair_mean_mean']:.3f} | "
                     f"{r['central_local_mean']:.3f} → {r['central_inv_mean']:.3f} | "
                     f"{r['llsa_local_mean']:.3f} → {r['llsa_inv_mean']:.3f} | {r['delta_ari_mean']:+.3f} | "
                     f"{r['alarms_local']} → {r['alarms_inv']} |")
    lines += [
        "", f"Maximum absolute RMS discrepancy versus direct distances = "
        f"{max(float(r['rms_abs_error']) for r in shifts):.3e}.",
        "",
        "## Table 16. Anchor construction at s=1",
        "",
        "Panel a uses the Stage 5a random-anchor mixture and Stage 7 Digits and USPS splits. "
        "The private blocks, bandwidth, rank, anchor count and final k-means seed are paired. "
        "Panel b uses the same private blocks for covariance controls. "
        "Each seed first takes the minimum last singular value and maximum condition number "
        "of the non-reference anchor cross-products. The table averages these extrema across seeds. "
        "The affinity column averages all private-to-anchor entries. "
        "The alarm count uses λmax > 1.01 or minimum degree ≤ 0. All scores use unclipped Variant B.",
        "",
        "| Panel | Dataset | Generator | ACC | ARI | NMI | γ min | κ max | Mean affinity | Mean λmax | Alarms |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in arows:
        lines.append(f"| {r['panel']} | {r['dataset']} | {r['generator']} | {pm(r,'ACC')} | "
                     f"{pm(r,'ARI')} | {pm(r,'NMI')} | {r['gamma_min_mean']:.2e} | "
                     f"{r['kappa_max_mean']:.2e} | {r['K_XA_mean']:.3f} | "
                     f"{r['lambda_max_mean']:.4f} | {r['alarms']}/10 |")
    (out / "supplementary_simulations_summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--summarize-only", action="store_true",
                        help="Check archived pairs and regenerate summaries without fitting models")
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(exist_ok=True, parents=True)
    if not args.summarize_only:
        with threadpool_limits(limits=1):
            shifts = list(shift_rows())
            anchors = list(anchor_rows())
        write_csv(out / "table13_per_seed.csv", shifts)
        write_csv(out / "table16_per_seed.csv", anchors)
        metadata = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                        sklearn=sklearn.__version__, threads=1, seeds=list(SEEDS),
                        script_sha256=digest_file(Path(__file__)),
                        datasets={name: digest(real_spec(name).X) for name in ("breast_cancer","digits","usps")})
        (out / "environment.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    summarize(out)
    print(f"Saved Tables 13 and 16 in {out}", flush=True)


def digest_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    main()
