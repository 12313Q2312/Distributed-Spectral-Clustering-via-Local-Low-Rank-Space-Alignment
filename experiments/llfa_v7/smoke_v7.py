"""Fast, offline smoke verification (`reproduce.py --mode smoke-v7 --offline --output <DIR>`).

Executes an end-to-end miniature pipeline on built-in Wine & synthetic data (3 seeds x 2 regimes),
exercising local factorization, Procrustes & GPA alignment, conditioning/degree diagnostics,
dual & whitened readouts, Pre/Post/DML/Centralized comparators, paired statistics, and 1 vector PDF figure.
"""
from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import eigh, subspace_angles
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
from sklearn.datasets import load_wine
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_info, threadpool_limits

from experiments.llfa_v7.audit_krylov import bracket_with_stats, excess, strict_verdict
from experiments.llfa_v7.offline_guard import (
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    enforce_offline,
    prepare_fresh_output_dir,
)
from src.v7_align import (
    align_gpa_consensus,
    align_to_reference,
    inter_reference_disagreement,
    select_reference_conditioned,
    select_reference_largest_first,
)


def _git_sha(repo_root: Path) -> str:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=True,
        )
        return r.stdout.strip()
    except Exception:
        return "unknown"


def _rbf(X: np.ndarray, Y: np.ndarray, sigma: float) -> np.ndarray:
    return np.exp(-cdist(X, Y, "sqeuclidean") / (2.0 * sigma * sigma))


def _dual_readout(F: np.ndarray, k: int):
    d = F @ F.sum(axis=0)
    Y = F / np.sqrt(np.maximum(d, 1.0e-12))[:, None]
    G = 0.5 * (Y.T @ Y + (Y.T @ Y).T)
    vals, vecs = np.linalg.eigh(G)
    idx = np.argsort(vals)[::-1][:k]
    lam = vals[idx]
    V = vecs[:, idx]
    U = (Y @ V) / np.sqrt(np.maximum(lam, 1.0e-12))[None, :]
    return U, float(d.min()), float(vals[-1])


def _cluster_ari(U: np.ndarray, y: np.ndarray, k: int, seed: int) -> tuple[float, np.ndarray]:
    Un = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1.0e-12)
    pred = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Un)
    return float(adjusted_rand_score(y, pred)), pred


def run_smoke_v7(out_dir: Path, repo_root: Path, offline: bool = True) -> dict:
    t0 = perf_counter()
    target = prepare_fresh_output_dir(out_dir, allow_resume=False)

    with enforce_offline(offline), threadpool_limits(1):
        ds = load_wine()
        X_full, y_full = ds.data, ds.target
        k = len(np.unique(y_full))
        rows: list[dict] = []

        for seed in (301, 302, 303):
            for mode in ("random", "shift"):
                rng = np.random.default_rng(seed)
                anc_idx = np.sort(rng.choice(len(y_full), 2 * k, replace=False))
                A_raw = X_full[anc_idx]
                Xp = np.delete(X_full, anc_idx, axis=0)
                yp = np.delete(y_full, anc_idx, axis=0)
                if mode == "random":
                    order = rng.permutation(len(yp))
                else:
                    sd0 = Xp.std(axis=0)
                    X0 = (Xp - Xp.mean(axis=0)) / np.where(sd0 > 0, sd0, 1.0)
                    pc = X0 @ np.linalg.svd(X0, full_matrices=False)[2][0]
                    if pc[np.argmax(np.abs(pc))] < 0:
                        pc = -pc
                    order = np.argsort((pc - pc.mean()) / pc.std() + 0.35 * rng.standard_normal(len(pc)))

                parts = [np.sort(ix) for ix in np.array_split(order, 5)]
                xs_raw = [Xp[ix] for ix in parts]
                y_ord = yp[np.concatenate(parts)]
                mu = sum(z.sum(axis=0) for z in xs_raw) / len(Xp)
                sd = np.sqrt(np.maximum(sum((z * z).sum(axis=0) for z in xs_raw) / len(Xp) - mu * mu, 0.0))
                sd[sd == 0] = 1.0
                xs = [(z - mu) / sd for z in xs_raw]
                A = (A_raw - mu) / sd
                sigma = float(sum(len(z) * pdist(z).mean() for z in xs) / len(Xp))

                X_all = np.vstack(xs)
                W = _rbf(X_all, X_all, sigma)
                d_true = W.sum(axis=1)
                S_true = W / np.sqrt(np.outer(d_true, d_true))
                _, U_true = eigh(S_true, subset_by_index=(len(X_all) - k, len(X_all) - 1))
                U_true = U_true[:, ::-1]
                cen_ari, cen_pred = _cluster_ari(U_true, y_ord, k, seed)

                Ps, Hs = [], []
                for z in xs:
                    Ki = _rbf(np.vstack([z, A]), np.vstack([z, A]), sigma)
                    vals, vecs = eigh(Ki, subset_by_index=(len(Ki) - k, len(Ki) - 1))
                    Phi = vecs[:, ::-1] * np.sqrt(vals[::-1])
                    Ps.append(Phi[: len(z)])
                    Hs.append(Phi[len(z) :])

                res_def = align_to_reference(Ps, Hs, select_reference_largest_first(Ps))
                res_cond = select_reference_conditioned(Ps, Hs)
                res_gpa = align_gpa_consensus(Ps, Hs)
                dis = inter_reference_disagreement(Ps, Hs)

                lam_B, V_B = np.linalg.eigh(_rbf(A, A, sigma))
                lam_B, V_B = lam_B[::-1], V_B[:, ::-1]
                ok = lam_B > 1.0e-10 * lam_B[0]
                Z = _rbf(X_all, A, sigma) @ (V_B[:, ok] / np.sqrt(lam_B[ok]))
                F_pre = Z[:, :k]
                _, V_Z = np.linalg.eigh(Z.T @ Z)
                F_post = Z @ V_Z[:, ::-1][:, :k]

                # DML c=5 representatives per worker
                c_rep = 5
                centers, ridx = [], []
                for j, z in enumerate(xs):
                    km = KMeans(n_clusters=c_rep, n_init=3, random_state=seed + j).fit(z)
                    centers.append(km.cluster_centers_)
                    ridx.append(km.labels_ + c_rep * j)
                Zc = np.vstack(centers)
                Wc = _rbf(Zc, Zc, sigma)
                dc = Wc.sum(axis=1)
                Sc = Wc / np.sqrt(np.outer(dc, dc))
                _, Uc = eigh(Sc, subset_by_index=(len(Zc) - k, len(Zc) - 1))
                Uc = Uc[:, ::-1] / np.maximum(np.linalg.norm(Uc[:, ::-1], axis=1, keepdims=True), 1.0e-12)
                dml_lbl = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Uc)[np.concatenate(ridx)]
                dml_ari = float(adjusted_rand_score(y_ord, dml_lbl))

                F = res_def["F"]
                U_def, dmin, lmax = _dual_readout(F, k)
                llfa_ari, llfa_pred = _cluster_ari(U_def, y_ord, k, seed)
                llfa_sin = float(np.sin(subspace_angles(U_true, U_def)[0]))
                alarm = int(dmin <= 0.0 or lmax > 1.01)
                U_w = np.linalg.svd(F, full_matrices=False)[0][:, :k]
                whiten_ari, _ = _cluster_ari(U_w, y_ord, k, seed)

                U_cond, _, _ = _dual_readout(res_cond["F"], k)
                cond_ari, _ = _cluster_ari(U_cond, y_ord, k, seed)
                U_gpa, _, _ = _dual_readout(res_gpa["F"], k)
                gpa_ari, _ = _cluster_ari(U_gpa, y_ord, k, seed)

                U_pre, _, _ = _dual_readout(F_pre, k)
                pre_ari, _ = _cluster_ari(U_pre, y_ord, k, seed)
                U_post, _, _ = _dual_readout(F_post, k)
                post_ari, _ = _cluster_ari(U_post, y_ord, k, seed)

                P_pen = excess(F @ F.T - W)
                GX = float(np.sum(F * F) - np.sum(F_pre * F_pre))
                Gpost = float(np.sum(F * F) - np.sum(F_post * F_post))
                bstats = bracket_with_stats(F, W, levels=2)

                rows.append(
                    {
                        "dataset": "Wine",
                        "seed": seed,
                        "mode": mode,
                        "sigma": sigma,
                        "GX": GX,
                        "Gpost": Gpost,
                        "P": P_pen,
                        "nuc_llfa": float(len(X_all) - np.sum(F * F) + P_pen),
                        "nuc_pre": float(len(X_all) - np.sum(F_pre * F_pre)),
                        "nuc_post": float(len(X_all) - np.sum(F_post * F_post)),
                        "verdict_pre": strict_verdict(bstats[1]["lo"], bstats[1]["hi"], GX),
                        "verdict_post": strict_verdict(bstats[1]["lo"], bstats[1]["hi"], Gpost),
                        "central_ari": cen_ari,
                        "llfa_ari": llfa_ari,
                        "llfa_vs_central_ari": float(adjusted_rand_score(cen_pred, llfa_pred)),
                        "cond_ref_ari": cond_ari,
                        "gpa_ari": gpa_ari,
                        "trig_whiten_ari": whiten_ari if alarm else llfa_ari,
                        "pre_ari": pre_ari,
                        "post_ari": post_ari,
                        "dml_ari": dml_ari,
                        "llfa_sin": llfa_sin,
                        "gamma_norm_min": res_def["gamma_norm_min"],
                        "ref_disagree": dis,
                        "alarm_orig": alarm,
                    }
                )

        df = pd.DataFrame(rows)
        csv_text = df.to_csv(index=False, lineterminator="\n")
        csv_sha = atomic_write_text(target / "smoke_trials.csv", csv_text)

        summary = (
            df.groupby("mode")[
                ["central_ari", "llfa_ari", "cond_ref_ari", "gpa_ari", "pre_ari", "post_ari", "dml_ari", "llfa_sin"]
            ]
            .agg(["mean", "std"])
            .round(4)
        )
        summary.columns = [f"{a}_{b}" for a, b in summary.columns]
        sum_sha = atomic_write_text(
            target / "smoke_summary.csv",
            summary.reset_index().to_csv(index=False, lineterminator="\n"),
        )

        # Export vector PDF smoke plot atomically
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
        for idx, md in enumerate(("random", "shift")):
            sub = df[df["mode"] == md]
            methods = ["llfa_ari", "cond_ref_ari", "gpa_ari", "pre_ari", "post_ari", "central_ari"]
            labels = ["LLFA", "CondRef", "GPA", "Pre", "Post", "Central"]
            means = [float(sub[m].mean()) for m in methods]
            axes[idx].bar(range(len(methods)), means, color=["#1B5682", "#2C7FB8", "#007B71", "#999999", "#B44B26", "#444444"])
            axes[idx].set_xticks(range(len(methods)))
            axes[idx].set_xticklabels(labels, rotation=25, fontsize=8)
            axes[idx].set_ylim(0.0, 1.05)
            axes[idx].set_title(f"Wine ({md}, n=3 seeds)", fontsize=9)
            if idx == 0:
                axes[idx].set_ylabel("Mean ARI")
        fig.tight_layout()
        tmp_fig = target / ".smoke_diagnostic.pdf.tmp"
        fig.savefig(tmp_fig, format="pdf", bbox_inches="tight")
        plt.close(fig)
        fig_bytes = tmp_fig.read_bytes()
        tmp_fig.unlink()
        fig_sha = atomic_write_bytes(target / "smoke_diagnostic.pdf", fig_bytes)

        elapsed_s = perf_counter() - t0
        meta = {
            "mode": "smoke-v7",
            "offline": bool(offline),
            "git_sha": _git_sha(repo_root),
            "command": " ".join(sys.argv),
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "packages": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "matplotlib": matplotlib.__version__,
            },
            "threadpool": threadpool_info(),
            "seeds": [301, 302, 303],
            "elapsed_seconds": round(elapsed_s, 3),
            "outputs": {
                "smoke_trials.csv": {"rows": len(df), "sha256": csv_sha},
                "smoke_summary.csv": {"rows": len(summary), "sha256": sum_sha},
                "smoke_diagnostic.pdf": {"bytes": len(fig_bytes), "sha256": fig_sha},
            },
            "status": "SUCCESS",
        }
        atomic_write_json(target / "SUCCESS_MANIFEST.json", meta)
        print(f"[PASS] smoke-v7 wrote {len(df)} trials and smoke_diagnostic.pdf to {target} ({elapsed_s:.2f}s)")
        return meta
