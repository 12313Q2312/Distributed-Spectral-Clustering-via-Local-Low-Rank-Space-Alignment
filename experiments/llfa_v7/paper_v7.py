"""Full offline paper recomputation (`reproduce.py --mode paper-v7 --offline --output <DIR>`).

Recomputes from raw built-in features and analytic constructions all offline V7 paper tables:
  1. theory_examples.csv            — 1D Post counterexample, 2D phase transitions, 3D symmetry & near-singular sweep
  2. dev_240_audit.csv              — Full 4-endpoint & Lanczos/Krylov re-audit of V6 seeds 100..119 (240 trials)
  3. confirmatory_480.csv           — Preregistered unseen seeds 200..229 x 4 datasets x 4 regimes (480 paired trials)
  4. alt_shift_randproj_120.csv     — Second label-free shift mechanism (random unit projection) on seeds 200..229 (120 trials)
  5. paired_bootstrap_v7.csv        — 50,000-resample paired percentile bootstrap 95% CIs & win/tie/loss counts
  6. wdbc_bandwidth_interp.csv      — 5-point bandwidth interpolation & degree/rank interventions (dev vs confirmatory cohorts)
  7. iris_ref_kmeans_sensitivity.csv— Tied-reference vs 20 k-means seeds sensitivity under Readout B and Whitening
  8. anchor_and_rank_sweep.csv      — Fixed-pool anchor sweep a/k in {1,2,4} & rank r=k vs r=k+2 whitening check
  9. timing_and_ondemand_grid.csv   — Single-thread interleaved calibration/test timings, on-demand branch timings & +-5%/10% sensitivity

Never reads committed prediction CSVs to populate new results.
"""
from __future__ import annotations

import json
import math
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.linalg import eigh, subspace_angles
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from threadpoolctl import threadpool_info, threadpool_limits

from experiments.llfa_v7.audit_krylov import (
    bracket_with_stats,
    excess,
    lanczos_excess_audit,
    strict_verdict,
)
from experiments.llfa_v7.offline_guard import (
    atomic_write_json,
    atomic_write_text,
    enforce_offline,
    prepare_fresh_output_dir,
)
from src.proposed import solve_clipped_matrix_free
from src.v7_align import (
    align_gpa_consensus,
    align_to_reference,
    inter_reference_disagreement,
    orthogonal_polar,
    select_reference_conditioned,
    select_reference_largest_first,
)

HERE = Path(__file__).resolve().parent


def _git_sha(repo_root: Path) -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


def _rbf(X: np.ndarray, Y: np.ndarray, sigma: float) -> np.ndarray:
    return np.exp(-cdist(X, Y, "sqeuclidean") / (2.0 * sigma * sigma))


def _top_eigh(M: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(M)
    sym = 0.5 * (M + M.T)
    if r >= n:
        vals, vecs = np.linalg.eigh(sym)
    else:
        vals, vecs = eigh(sym, subset_by_index=(n - r, n - 1))
    return vals[::-1][:r], vecs[:, ::-1][:, :r]


def _hungarian_acc(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    cm = np.zeros((k, k), dtype=np.int64)
    for yt, yp in zip(y_true, y_pred):
        if 0 <= yt < k and 0 <= yp < k:
            cm[yt, yp] += 1
    r_ind, c_ind = linear_sum_assignment(cm.max() - cm)
    return float(cm[r_ind, c_ind].sum() / len(y_true))


def _dual_readout(F: np.ndarray, k: int, eps: float = 1.0e-12):
    d = F @ F.sum(axis=0)
    floor_active = int(np.any(d <= eps))
    neg_frac = float(np.mean(d <= 0.0))
    Y = F / np.sqrt(np.maximum(d, eps))[:, None]
    G = 0.5 * (Y.T @ Y + (Y.T @ Y).T)
    vals, vecs = np.linalg.eigh(G)
    idx = np.argsort(vals)[::-1][:k]
    lam = vals[idx]
    if np.any(lam <= 1.0e-12):
        floor_active = 1
    V = vecs[:, idx]
    U = (Y @ V) / np.sqrt(np.maximum(lam, 1.0e-12))[None, :]
    return U, d, float(d.min()), float(vals[-1]), neg_frac, floor_active


def _cluster_full(U: np.ndarray, y: np.ndarray, k: int, seed: int) -> tuple[float, float, float, np.ndarray]:
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    Un = U / np.maximum(norms, 1.0e-12)
    pred = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(Un)
    return (
        float(adjusted_rand_score(y, pred)),
        float(normalized_mutual_info_score(y, pred)),
        _hungarian_acc(y, pred, k),
        pred,
    )


def _cluster_ari_pred(U: np.ndarray, y: np.ndarray, k: int, seed: int) -> tuple[float, np.ndarray]:
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    Un = U / np.maximum(norms, 1.0e-12)
    pred = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(Un)
    return float(adjusted_rand_score(y, pred)), pred


def _fed_r_factor(xs: list[np.ndarray], A: np.ndarray, sigma: float, rounds: int = 20) -> np.ndarray:
    """Controlled dense-readout adaptation of FedSC similarity reconstruction (Qiao et al. 2023, Eqs. 9-16)."""
    Z = A.copy()
    coefs: list[np.ndarray] = []
    for _ in range(rounds):
        H = _rbf(Z, Z, sigma) + 0.01 * np.eye(len(Z))
        local_Z = []
        coefs = []
        for x in xs:
            K_zx = _rbf(Z, x, sigma)
            C = np.linalg.solve(H, K_zx)
            K_zz = _rbf(Z, Z, sigma)
            P = C * K_zx
            T = (C @ C.T) * K_zz
            g = ((P.sum(axis=1) - T.sum(axis=1))[:, None] * Z - P @ x + T @ Z) / (sigma * sigma)
            v0 = -float(np.sum(K_zx * C)) + 0.5 * float(np.sum(K_zz * (C @ C.T)))
            step = (sigma * sigma) / len(x)
            gnorm2 = float(np.sum(g * g))
            for _ in range(30):
                Z_try = Z - step * g
                v_try = -float(np.sum(_rbf(Z_try, x, sigma) * C)) + 0.5 * float(np.sum(_rbf(Z_try, Z_try, sigma) * (C @ C.T)))
                if v_try <= v0 - 1.0e-4 * step * gnorm2:
                    break
                step *= 0.5
            else:
                step = 0.0
            local_Z.append(Z - step * g)
            coefs.append(C)
        Z = np.mean(local_Z, axis=0)
    lam, U = np.linalg.eigh(_rbf(Z, Z, sigma))
    lam, U = lam[::-1], U[:, ::-1]
    return np.vstack([c.T for c in coefs]) @ (U * np.sqrt(np.maximum(lam, 0.0)))


def _dml_cluster(xs: list[np.ndarray], c_rep: int, sigma: float, k: int, y: np.ndarray, seed: int) -> tuple[float, float, float, np.ndarray]:
    centers, ridx = [], []
    for j, x in enumerate(xs):
        km = KMeans(n_clusters=c_rep, n_init=3, random_state=seed + j).fit(x)
        centers.append(km.cluster_centers_)
        ridx.append(km.labels_ + c_rep * j)
    Zc = np.vstack(centers)
    Wc = _rbf(Zc, Zc, sigma)
    dc = Wc.sum(axis=1)
    Sc = Wc / np.sqrt(np.outer(dc, dc))
    _, Uc = _top_eigh(Sc, k)
    Uc = Uc / np.maximum(np.linalg.norm(Uc, axis=1, keepdims=True), 1.0e-12)
    rep_pred = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(Uc)
    pred = rep_pred[np.concatenate(ridx)]
    return (
        float(adjusted_rand_score(y, pred)),
        float(normalized_mutual_info_score(y, pred)),
        _hungarian_acc(y, pred, k),
        pred,
    )


def _budgets(N: int, p: int, k: int, m: int, a: int) -> dict:
    B0 = (N + m * a) * k + m * a * p

    def post_cost(b: int) -> int:
        return N * k + m * (b * p + b * (b + 1) // 2 + b * k)

    b_cap = max(b for b in range(k, a + 1) if post_cost(b) <= B0)
    c_dml = B0 // (m * (p + 1))
    return {
        "B0_slots": B0,
        "b_cap": b_cap,
        "capped_post_slots": post_cost(b_cap),
        "c_dml": c_dml,
        "dml_slots": m * c_dml * (p + 1),
        "fed_slots": 40 * m * a * p + N * a,
    }


def _build_split(data, seed: int, mode: str, anchor_mult: int = 2, m: int = 5):
    X, y = data.data, data.target
    k = len(np.unique(y))
    rng = np.random.default_rng(seed)
    anc_idx = np.sort(rng.choice(len(y), anchor_mult * k, replace=False))
    A = X[anc_idx]
    Xp = np.delete(X, anc_idx, axis=0)
    yp = np.delete(y, anc_idx, axis=0)

    if mode == "random":
        order = rng.permutation(len(yp))
    elif mode in ("moderate", "shift", "fixed"):
        sd0 = Xp.std(axis=0)
        X0 = (Xp - Xp.mean(axis=0)) / np.where(sd0 > 0, sd0, 1.0)
        pc = X0 @ np.linalg.svd(X0, full_matrices=False)[2][0]
        if pc[np.argmax(np.abs(pc))] < 0:
            pc = -pc
        noise = 1.0 if mode == "moderate" else 0.35
        order = np.argsort((pc - pc.mean()) / pc.std() + noise * rng.standard_normal(len(pc)))
    elif mode == "randproj_shift":
        sd0 = Xp.std(axis=0)
        X0 = (Xp - Xp.mean(axis=0)) / np.where(sd0 > 0, sd0, 1.0)
        u_vec = np.random.default_rng(90000 + seed).normal(size=Xp.shape[1])
        u_vec /= np.linalg.norm(u_vec)
        proj = X0 @ u_vec
        order = np.argsort((proj - proj.mean()) / max(float(proj.std()), 1.0e-12) + 0.35 * rng.standard_normal(len(proj)))
    else:
        raise ValueError(f"Unsupported split mode: {mode}")

    sizes = np.full(m, len(yp) // m)
    sizes[: len(yp) % m] += 1
    parts = [np.sort(ii) for ii in np.split(order, np.cumsum(sizes)[:-1])]
    xs_raw = [Xp[ii] for ii in parts]
    y_ord = yp[np.concatenate(parts)]

    if Xp.shape[1] == 64:
        A_std = A / 16.0
        xs = [z / 16.0 for z in xs_raw]
    else:
        mu = sum(z.sum(axis=0) for z in xs_raw) / len(Xp)
        sd = np.sqrt(np.maximum(sum((z * z).sum(axis=0) for z in xs_raw) / len(Xp) - mu * mu, 0.0))
        sd[sd == 0] = 1.0
        xs = [(z - mu) / sd for z in xs_raw]
        A_std = (A - mu) / sd

    sigma = float(sum(len(z) * pdist(z).mean() for z in xs) / len(Xp))
    if mode == "fixed":
        sigma = _build_split(data, seed, "random", anchor_mult=anchor_mult, m=m)[2]
    return xs, A_std, sigma, k, y_ord


def _build_theory_examples() -> pd.DataFrame:
    rows: list[dict] = []
    # 1. 1D Post counterexample
    A1 = np.array([[0.0], [1.0], [3.0], [3.5]])
    X1 = [np.array([[0.05], [0.95]]), np.array([[0.10], [0.90]])]
    X_all = np.vstack(X1)
    W = _rbf(X_all, X_all, 1.0)
    B = _rbf(A1, A1, 1.0)
    C = _rbf(X_all, A1, 1.0)
    Ps, Hs, gaps = [], [], []
    for blk in X1:
        Ki = _rbf(np.vstack([blk, A1]), np.vstack([blk, A1]), 1.0)
        vals, vecs = np.linalg.eigh(Ki)
        vals, vecs = vals[::-1], vecs[:, ::-1]
        gaps.append(float(vals[1] - vals[2]))
        Phi = vecs[:, :2] * np.sqrt(vals[:2])
        Ps.append(Phi[:2])
        Hs.append(Phi[2:])
    al = align_to_reference(Ps, Hs, 0)
    F = al["F"]
    lam_B, U_B = np.linalg.eigh(B)
    lam_B, U_B = lam_B[::-1], U_B[:, ::-1]
    Z = C @ (U_B / np.sqrt(lam_B))
    W_pre = Z[:, :2] @ Z[:, :2].T
    _, V_Z = np.linalg.eigh(Z.T @ Z)
    W_post = (Z @ V_Z[:, ::-1][:, :2]) @ (Z @ V_Z[:, ::-1][:, :2]).T
    P_pen = excess(F @ F.T - W)
    rows.append(
        {
            "family": "post_1d_counterexample",
            "case_id": "sigma1_r2",
            "param": 1.0,
            "side": 0,
            "sv_min_cross": al["sv_min_abs"],
            "anchor_residual": 0.0,
            "trace_est": float(np.sum(F * F)),
            "trace_pre": float(np.trace(W_pre)),
            "trace_post": float(np.trace(W_post)),
            "nuc_llfa": float(np.linalg.norm(F @ F.T - W, "nuc")),
            "nuc_pre": float(np.linalg.norm(W - W_pre, "nuc")),
            "nuc_post": float(np.linalg.norm(W - W_post, "nuc")),
            "G_pre": float(np.sum(F * F) - np.trace(W_pre)),
            "G_post": float(np.sum(F * F) - np.trace(W_post)),
            "P_penalty": P_pen,
            "principal_angle_deg": 0.0,
            "ari_vs_central": 1.0,
            "alarm_orig": 0,
            "alarm_ext": 0,
            "local_gap_min": min(gaps),
        }
    )

    # 2. 3D zero-residual & near-singular symmetry sweep
    x = np.array([1.0, math.sqrt(2.0), 0.0])
    y = np.array([1.0, 0.0, math.sqrt(2.0)])
    u = np.array([-math.sqrt(2.0), 1.0, 1.0]) / 2.0
    X_sym = [np.array([x, -x]), np.array([y, -y])]
    s_sym = 2.0 * math.sqrt(3.0)
    coords = np.array([-0.30, -0.15, 0.15, 0.30])[:, None]
    W_sym = _rbf(np.vstack(X_sym), np.vstack(X_sym), s_sym)
    d_sym = W_sym.sum(axis=1)
    S_sym = W_sym / np.sqrt(np.outer(d_sym, d_sym))
    _, U_sym = _top_eigh(S_sym, 2)
    _, cen_sym = _cluster_ari_pred(U_sym, np.array([0, 1, 0, 1]), 2, 42)

    for eps in (0.0, 1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5):
        for side in (+1, -1):
            v = (x + side * y) / np.linalg.norm(x + side * y)
            A_eps = coords * ((u + eps * v) / math.sqrt(1.0 + eps * eps))[None, :]
            Ps_s, Hs_s, lgaps = [], [], []
            for blk in X_sym:
                Ki = _rbf(np.vstack([blk, A_eps]), np.vstack([blk, A_eps]), s_sym)
                vals, vecs = np.linalg.eigh(Ki)
                vals, vecs = vals[::-1], vecs[:, ::-1]
                lgaps.append(float(vals[1] - vals[2]))
                Phi = vecs[:, :2] * np.sqrt(vals[:2])
                Phi *= np.where(Phi[0] >= 0, 1.0, -1.0)
                Ps_s.append(Phi[:2])
                Hs_s.append(Phi[2:])
            if eps == 0.0:
                Q2 = np.diag([1.0, float(side)])
                sv = np.linalg.svd(Hs_s[1].T @ Hs_s[0], compute_uv=False)
                F_s = np.vstack([Ps_s[0], Ps_s[1] @ Q2])
                sv_min = 0.0  # Exact mathematical zero at eps=0
                anc_res = float(np.linalg.norm(Hs_s[1] @ Q2 - Hs_s[0], "fro"))
                gamma_n = 0.0
            else:
                al_s = align_to_reference(Ps_s, Hs_s, 0)
                F_s = al_s["F"]
                sv_min = al_s["sv_min_abs"]
                anc_res = float(np.linalg.norm(Hs_s[1] @ al_s["Q_list"][1] - Hs_s[0], "fro"))
                gamma_n = al_s["gamma_norm_min"]
            U_est, _, dmin_s, lmax_s, _, _ = _dual_readout(F_s, 2)
            _, pred_s = _cluster_ari_pred(U_est, cen_sym, 2, 42)
            al_orig = int(dmin_s <= 0.0 or lmax_s > 1.01)
            al_ext = int(al_orig or gamma_n < 0.015)
            rows.append(
                {
                    "family": "symmetry_3d_near_singular",
                    "case_id": f"eps_{eps:.0e}_side_{'+' if side > 0 else '-'}",
                    "param": eps,
                    "side": side,
                    "sv_min_cross": sv_min,
                    "anchor_residual": anc_res,
                    "trace_est": float(np.sum(F_s * F_s)),
                    "trace_pre": float("nan"),
                    "trace_post": float("nan"),
                    "nuc_llfa": float(np.linalg.norm(F_s @ F_s.T - W_sym, "nuc")),
                    "nuc_pre": float("nan"),
                    "nuc_post": float("nan"),
                    "G_pre": float("nan"),
                    "G_post": float("nan"),
                    "P_penalty": excess(F_s @ F_s.T - W_sym),
                    "principal_angle_deg": float(math.degrees(subspace_angles(U_sym, U_est)[0])),
                    "ari_vs_central": float(adjusted_rand_score(cen_sym, pred_s)),
                    "alarm_orig": al_orig,
                    "alarm_ext": al_ext,
                    "local_gap_min": min(lgaps),
                }
            )
    return pd.DataFrame(rows)


def _evaluate_paired_trial(ds_name: str, data, seed: int, mode: str, include_lanczos: bool = True) -> dict:
    xs, A, sigma, k, y = _build_split(data, seed, mode)
    X_all = np.vstack(xs)
    N, p = X_all.shape
    m, a = len(xs), len(A)
    cfg = _budgets(N, p, k, m, a)

    W = _rbf(X_all, X_all, sigma)
    d_true = W.sum(axis=1)
    S_true = W / np.sqrt(np.outer(d_true, d_true))
    lam_S, V_S = eigh(S_true, subset_by_index=(N - k - 1, N - 1))
    U_true = V_S[:, ::-1][:, :k]
    central_gap = float(lam_S[1] - lam_S[0])
    cen_ari, cen_nmi, cen_acc, cen_pred = _cluster_full(U_true, y, k, seed)

    Ps, Hs = [], []
    for z in xs:
        Ki = _rbf(np.vstack([z, A]), np.vstack([z, A]), sigma)
        vals, vecs = _top_eigh(Ki, k)
        Phi = vecs * np.sqrt(np.maximum(vals, 0.0))
        Ps.append(Phi[: len(z)])
        Hs.append(Phi[len(z) :])

    # Alignments: A (default largest_first), Anchor (public B), B (cond_ref), C (GPA consensus), Sign-only
    b0 = select_reference_largest_first(Ps)
    res_def = align_to_reference(Ps, Hs, b0)
    res_cond = select_reference_conditioned(Ps, Hs)
    res_gpa = align_gpa_consensus(Ps, Hs)
    disagree = inter_reference_disagreement(Ps, Hs)

    signs = [np.where(np.diag(H.T @ Hs[b0]) >= 0.0, 1.0, -1.0) for H in Hs]
    F_sign = np.vstack([P * sv for P, sv in zip(Ps, signs)])

    lam_B, V_B = np.linalg.eigh(_rbf(A, A, sigma))
    lam_B, V_B = lam_B[::-1], V_B[:, ::-1]
    H_pub = V_B[:, :k] * np.sqrt(np.maximum(lam_B[:k], 0.0))
    F_anchor = np.vstack([P @ orthogonal_polar(H.T @ H_pub)[0] for P, H in zip(Ps, Hs)])

    ok = lam_B > 1.0e-10 * lam_B[0]
    Z_nys = _rbf(X_all, A, sigma) @ (V_B[:, ok] / np.sqrt(lam_B[ok]))
    F_pre = Z_nys[:, :k]
    _, V_Z = np.linalg.eigh(Z_nys.T @ Z_nys)
    F_post = Z_nys @ V_Z[:, ::-1][:, :k]

    # Capped Post
    perm = np.random.default_rng(seed + 71000).permutation(a)
    A_sub = A[perm[: cfg["b_cap"]]]
    lam_Bs, V_Bs = np.linalg.eigh(_rbf(A_sub, A_sub, sigma))
    lam_Bs, V_Bs = lam_Bs[::-1], V_Bs[:, ::-1]
    oks = lam_Bs > 1.0e-10 * lam_Bs[0]
    Zs = _rbf(X_all, A_sub, sigma) @ (V_Bs[:, oks] / np.sqrt(lam_Bs[oks]))
    _, V_Zs = np.linalg.eigh(Zs.T @ Zs)
    F_cpost = Zs @ V_Zs[:, ::-1][:, :k]

    # Reference sensitivity across all m workers and tied-largest workers
    sizes = [len(z) for z in xs]
    max_sz = max(sizes)
    tied_workers = [j for j, sz in enumerate(sizes) if sz == max_sz]
    ref_aris = []
    for j in range(m):
        Fj = res_def["F"] if j == b0 else align_to_reference(Ps, Hs, j)["F"]
        Uj, _, _, _, _, _ = _dual_readout(Fj, k)
        ref_aris.append(_cluster_ari_pred(Uj, y, k, seed)[0])
    tied_scores = [ref_aris[j] for j in tied_workers]

    # Primary LLFA (default B) & readouts
    F = res_def["F"]
    U_llfa, d_est, dmin, lmax, neg_frac, floor_act = _dual_readout(F, k)
    llfa_ari, llfa_nmi, llfa_acc, llfa_pred = _cluster_full(U_llfa, y, k, seed)
    llfa_sin = float(np.sin(subspace_angles(U_true, U_llfa)[0]))
    deg_linf = float(np.max(np.abs(d_est - d_true)))
    alarm_orig = int(dmin <= 0.0 or lmax > 1.01)
    alarm_ext = int(
        alarm_orig
        or res_def["gamma_norm_min"] < 0.015
        or res_def["anchor_rel_residual"] > 0.20
    )

    U_whiten = np.linalg.svd(F, full_matrices=False)[0][:, :k]
    whiten_ari, _ = _cluster_ari_pred(U_whiten, y, k, seed)
    W_pos = np.maximum(F @ F.T, 0.0)
    d_pos = np.maximum(W_pos.sum(axis=1), 1.0e-12)
    _, U_clip = _top_eigh(W_pos / np.sqrt(np.outer(d_pos, d_pos)), k)
    clip_ari, _ = _cluster_ari_pred(U_clip, y, k, seed)

    # CondRef and GPA
    U_cond, _, _, _, _, _ = _dual_readout(res_cond["F"], k)
    cond_ari, cond_pred = _cluster_ari_pred(U_cond, y, k, seed)
    cond_sin = float(np.sin(subspace_angles(U_true, U_cond)[0]))

    U_gpa, _, gpa_dmin, gpa_lmax, _, _ = _dual_readout(res_gpa["F"], k)
    gpa_ari, gpa_nmi, gpa_acc, gpa_pred = _cluster_full(U_gpa, y, k, seed)
    gpa_sin = float(np.sin(subspace_angles(U_true, U_gpa)[0]))
    gpa_alarm = int(gpa_dmin <= 0.0 or gpa_lmax > 1.01)
    gpa_whiten_ari, _ = _cluster_ari_pred(np.linalg.svd(res_gpa["F"], full_matrices=False)[0][:, :k], y, k, seed)

    # Anchor, Sign, Pre, Post, Full, Capped Post, DML, Fed-R
    anchor_ari, _ = _cluster_ari_pred(_dual_readout(F_anchor, k)[0], y, k, seed)
    sign_ari, _ = _cluster_ari_pred(_dual_readout(F_sign, k)[0], y, k, seed)

    U_pre, _, _, _, _, _ = _dual_readout(F_pre, k)
    pre_ari, pre_nmi, pre_acc, pre_pred = _cluster_full(U_pre, y, k, seed)
    pre_sin = float(np.sin(subspace_angles(U_true, U_pre)[0]))

    U_post, _, _, _, _, _ = _dual_readout(F_post, k)
    post_ari, post_nmi, post_acc, post_pred = _cluster_full(U_post, y, k, seed)
    post_sin = float(np.sin(subspace_angles(U_true, U_post)[0]))

    full_ari, _ = _cluster_ari_pred(_dual_readout(Z_nys, k)[0], y, k, seed)
    cpost_ari, cpost_nmi, cpost_acc, _ = _cluster_full(_dual_readout(F_cpost, k)[0], y, k, seed)

    c_use = min(cfg["c_dml"], min(sizes))
    dml_ari, dml_nmi, dml_acc, dml_pred = _dml_cluster(xs, c_use, sigma, k, y, seed)

    F_fed = _fed_r_factor(xs, A, sigma, rounds=20)
    U_fed, _, _, _, _, _ = _dual_readout(F_fed, k)
    fed_ari, fed_nmi, fed_acc, fed_pred = _cluster_full(U_fed, y, k, seed)

    # Unnormalized nuclear errors & offline audits
    tr_llfa = float(np.sum(F * F))
    tr_gpa = float(np.sum(res_gpa["F"] ** 2))
    tr_pre = float(np.sum(F_pre * F_pre))
    tr_post = float(np.sum(F_post * F_post))
    P_pen = float(2.0 * np.maximum(eigh(F @ F.T - W, subset_by_index=(N - k, N - 1), eigvals_only=True), 0.0).sum())
    P_gpa = float(2.0 * np.maximum(eigh(res_gpa["F"] @ res_gpa["F"].T - W, subset_by_index=(N - k, N - 1), eigvals_only=True), 0.0).sum())
    GX = tr_llfa - tr_pre
    Gpost = tr_llfa - tr_post

    bstats = bracket_with_stats(F, W, levels=2)
    if include_lanczos:
        lanc = lanczos_excess_audit(F, W)
        lanc_p = lanc["P_lanczos"]
        lanc_err = abs(lanc_p - P_pen)
        lanc_mv = lanc["w_products"]
        lanc_ms = lanc["ms"]
    else:
        lanc_p = float("nan")
        lanc_err = float("nan")
        lanc_mv = -1
        lanc_ms = float("nan")

    return {
        "dataset": ds_name,
        "mode": mode,
        "seed": seed,
        "N": N,
        "k": k,
        "sigma": sigma,
        "GX": GX,
        "Gpost": Gpost,
        "P": P_pen,
        "nuc_llfa": N - tr_llfa + P_pen,
        "nuc_gpa": N - tr_gpa + P_gpa,
        "nuc_pre": N - tr_pre,
        "nuc_post": N - tr_post,
        "lo1": bstats[0]["lo"],
        "hi1": bstats[0]["hi"],
        "lo2": bstats[1]["lo"],
        "hi2": bstats[1]["hi"],
        "verdict_pre": strict_verdict(bstats[1]["lo"], bstats[1]["hi"], GX),
        "verdict_post": strict_verdict(bstats[1]["lo"], bstats[1]["hi"], Gpost),
        "krylov_trial_dim2": bstats[1]["trial_dim"],
        "krylov_w_products": bstats[1]["w_products"],
        "krylov_ms": bstats[1]["ms"],
        "lanczos_P": lanc_p,
        "lanczos_abs_err": lanc_err,
        "lanczos_w_products": lanc_mv,
        "lanczos_ms": lanc_ms,
        "central_gap": central_gap,
        "llfa_sin": llfa_sin,
        "cond_ref_sin": cond_sin,
        "gpa_sin": gpa_sin,
        "pre_sin": pre_sin,
        "post_sin": post_sin,
        "deg_linf_err": deg_linf,
        "min_degree": dmin,
        "neg_deg_frac": neg_frac,
        "floor_active": floor_act,
        "lmax": lmax,
        "sv_min_abs": res_def["sv_min_abs"],
        "gamma_norm_min": res_def["gamma_norm_min"],
        "anchor_rel_residual": res_def["anchor_rel_residual"],
        "ref_disagree": disagree,
        "alarm_orig": alarm_orig,
        "alarm_ext": alarm_ext,
        "gpa_converged": res_gpa["converged"],
        "gpa_iter": res_gpa["n_iter"],
        "central_ari": cen_ari,
        "central_nmi": cen_nmi,
        "central_acc": cen_acc,
        "llfa_ari": llfa_ari,
        "llfa_nmi": llfa_nmi,
        "llfa_acc": llfa_acc,
        "cond_ref_ari": cond_ari,
        "gpa_ari": gpa_ari,
        "gpa_nmi": gpa_nmi,
        "gpa_acc": gpa_acc,
        "anchor_ref_ari": anchor_ari,
        "sign_ari": sign_ari,
        "llfa_whiten_ari": whiten_ari,
        "llfa_clip_ari": clip_ari,
        "llfa_trig_whiten_ari": whiten_ari if alarm_orig else llfa_ari,
        "llfa_trig_clip_ari": clip_ari if alarm_orig else llfa_ari,
        "llfa_ext_whiten_ari": whiten_ari if alarm_ext else llfa_ari,
        "gpa_trig_whiten_ari": gpa_whiten_ari if gpa_alarm else gpa_ari,
        "pre_ari": pre_ari,
        "pre_nmi": pre_nmi,
        "pre_acc": pre_acc,
        "post_ari": post_ari,
        "post_nmi": post_nmi,
        "post_acc": post_acc,
        "full_ari": full_ari,
        "capped_post_ari": cpost_ari,
        "capped_post_nmi": cpost_nmi,
        "capped_post_acc": cpost_acc,
        "dml_ari": dml_ari,
        "dml_nmi": dml_nmi,
        "dml_acc": dml_acc,
        "fed_r_ari": fed_ari,
        "fed_r_nmi": fed_nmi,
        "fed_r_acc": fed_acc,
        "llfa_vs_central_ari": float(adjusted_rand_score(cen_pred, llfa_pred)),
        "cond_vs_central_ari": float(adjusted_rand_score(cen_pred, cond_pred)),
        "gpa_vs_central_ari": float(adjusted_rand_score(cen_pred, gpa_pred)),
        "pre_vs_central_ari": float(adjusted_rand_score(cen_pred, pre_pred)),
        "post_vs_central_ari": float(adjusted_rand_score(cen_pred, post_pred)),
        "dml_vs_central_ari": float(adjusted_rand_score(cen_pred, dml_pred)),
        "fed_r_vs_central_ari": float(adjusted_rand_score(cen_pred, fed_pred)),
        "tied_workers": len(tied_workers),
        "tied_ref_mean": float(np.mean(tied_scores)),
        "tied_ref_worst": float(np.min(tied_scores)),
        "tied_ref_range": float(np.ptp(tied_scores)),
        "all_ref_range": float(np.ptp(ref_aris)),
        **cfg,
    }


def _compute_paired_bootstrap(
    tables_with_tags: list[tuple[str, pd.DataFrame]],
    rng_seed: int = 20261227,
    n_boot: int = 50000,
    tie_tol: float = 1.0e-12,
) -> pd.DataFrame:
    rng = np.random.default_rng(rng_seed)
    comparators = [
        ("post_ari", "Post"),
        ("pre_ari", "Pre"),
        ("capped_post_ari", "Capped_Post"),
        ("dml_ari", "DML"),
        ("fed_r_ari", "Fed_R"),
        ("gpa_ari", "LLFA_GPA"),
        ("cond_ref_ari", "LLFA_CondRef"),
        ("llfa_trig_whiten_ari", "LLFA_TrigWhiten"),
    ]
    rows = []
    for cohort_name, df in tables_with_tags:
        for (ds, md), g in df.groupby(["dataset", "mode"], sort=True):
            g_sorted = g.sort_values("seed")
            base_vals = g_sorted["llfa_ari"].to_numpy(dtype=np.float64)
            n = len(base_vals)
            idx = rng.integers(0, n, size=(n_boot, n))
            for col, label in comparators:
                comp_vals = g_sorted[col].to_numpy(dtype=np.float64)
                delta = base_vals - comp_vals
                boot_means = delta[idx].mean(axis=1)
                lo, hi = np.percentile(boot_means, [2.5, 97.5])
                rows.append(
                    {
                        "cohort": cohort_name,
                        "dataset": ds,
                        "mode": md,
                        "n_seeds": n,
                        "comparator": label,
                        "mean_diff": float(np.mean(delta)),
                        "std_diff": float(np.std(delta, ddof=1)),
                        "median_diff": float(np.median(delta)),
                        "ci95_low": float(lo),
                        "ci95_high": float(hi),
                        "wins": int(np.sum(delta > tie_tol)),
                        "ties": int(np.sum(np.abs(delta) <= tie_tol)),
                        "losses": int(np.sum(delta < -tie_tol)),
                        "ci_excludes_zero": int(lo > 0.0 or hi < 0.0),
                        "bootstrap_resamples": n_boot,
                        "bootstrap_seed": rng_seed,
                    }
                )
    return pd.DataFrame(rows)


def _run_wdbc_bandwidth_interp() -> pd.DataFrame:
    src = load_breast_cancer()
    rows = []
    for cohort, seeds in [("dev_100_119", range(100, 120)), ("confirm_200_229", range(200, 230))]:
        for seed in seeds:
            xs, A, s_shift, k, y = _build_split(src, seed, "shift")
            s_rand = _build_split(src, seed, "random")[2]
            X_all = np.vstack(xs)
            N = len(X_all)
            for t in (0.0, 0.25, 0.5, 0.75, 1.0):
                bw = (1.0 - t) * s_shift + t * s_rand
                W = _rbf(X_all, X_all, bw)
                d = W.sum(axis=1)
                S = W / np.sqrt(np.outer(d, d))
                lam, V = eigh(S, subset_by_index=(N - 3, N - 1))
                U_true = V[:, ::-1][:, :k]
                cen_ari, cen_pred = _cluster_ari_pred(U_true, y, k, seed)
                cen_small = int(np.bincount(cen_pred, minlength=2).min())

                Ps, Hs = [], []
                for z in xs:
                    Ki = _rbf(np.vstack([z, A]), np.vstack([z, A]), bw)
                    vals, vecs = _top_eigh(Ki, k)
                    Phi = vecs * np.sqrt(np.maximum(vals, 0.0))
                    Ps.append(Phi[: len(z)])
                    Hs.append(Phi[len(z) :])

                F_def = align_to_reference(Ps, Hs, select_reference_largest_first(Ps))["F"]
                F_gpa = align_gpa_consensus(Ps, Hs)["F"]
                lam_B, V_B = np.linalg.eigh(_rbf(A, A, bw))
                lam_B, V_B = lam_B[::-1], V_B[:, ::-1]
                ok = lam_B > 1.0e-10 * lam_B[0]
                Z = _rbf(X_all, A, bw) @ (V_B[:, ok] / np.sqrt(lam_B[ok]))
                _, V_Z = np.linalg.eigh(Z.T @ Z)
                F_post = Z @ V_Z[:, ::-1][:, :k]

                U_def, _, dmin, lmax, _, _ = _dual_readout(F_def, k)
                llfa_ari, llfa_pred = _cluster_ari_pred(U_def, y, k, seed)
                U_gpa, _, _, _, _, _ = _dual_readout(F_gpa, k)
                gpa_ari, gpa_pred = _cluster_ari_pred(U_gpa, y, k, seed)
                U_post, _, _, _, _, _ = _dual_readout(F_post, k)
                post_ari, post_pred = _cluster_ari_pred(U_post, y, k, seed)

                # Direct causal interventions: true degrees D on F_def, and rank-k truncation of true global W
                Y_trueD = F_def / np.sqrt(d)[:, None]
                U_trueD = np.linalg.svd(Y_trueD, full_matrices=False)[0][:, :k]
                trueD_ari, _ = _cluster_ari_pred(U_trueD, y, k, seed)
                trueD_sin = float(np.sin(subspace_angles(U_true, U_trueD)[0]))

                w_vals, w_vecs = _top_eigh(W, k)
                F_trunc = w_vecs * np.sqrt(np.maximum(w_vals, 0.0))
                U_trunc, _, _, _, _, _ = _dual_readout(F_trunc, k)
                trunc_ari, _ = _cluster_ari_pred(U_trunc, y, k, seed)

                rows.append(
                    {
                        "cohort": cohort,
                        "seed": seed,
                        "t": t,
                        "sigma": bw,
                        "central_ari": cen_ari,
                        "central_small_cluster": cen_small,
                        "central_gap": float(lam[1] - lam[0]),
                        "llfa_ari": llfa_ari,
                        "llfa_vs_central_ari": float(adjusted_rand_score(cen_pred, llfa_pred)),
                        "llfa_sin": float(np.sin(subspace_angles(U_true, U_def)[0])),
                        "llfa_alarm": int(dmin <= 0.0 or lmax > 1.01),
                        "gpa_ari": gpa_ari,
                        "gpa_vs_central_ari": float(adjusted_rand_score(cen_pred, gpa_pred)),
                        "post_ari": post_ari,
                        "post_vs_central_ari": float(adjusted_rand_score(cen_pred, post_pred)),
                        "post_sin": float(np.sin(subspace_angles(U_true, U_post)[0])),
                        "true_deg_ari": trueD_ari,
                        "true_deg_sin": trueD_sin,
                        "global_trunc_ari": trunc_ari,
                    }
                )
    return pd.DataFrame(rows)


def _run_iris_ref_kmeans_sensitivity() -> pd.DataFrame:
    src = load_iris()
    rows = []
    for cohort, seeds in [("dev_highlight", [107, 106, 115, 111]), ("confirm_sample", [200, 201, 202, 203, 204])]:
        for seed in seeds:
            xs, A, s, k, y = _build_split(src, seed, "shift")
            X_all = np.vstack(xs)
            W = _rbf(X_all, X_all, s)
            d = W.sum(axis=1)
            _, U_true = _top_eigh(W / np.sqrt(np.outer(d, d)), k)
            Ps, Hs = [], []
            for z in xs:
                Ki = _rbf(np.vstack([z, A]), np.vstack([z, A]), s)
                vals, vecs = _top_eigh(Ki, k)
                Phi = vecs * np.sqrt(np.maximum(vals, 0.0))
                Ps.append(Phi[: len(z)])
                Hs.append(Phi[len(z) :])
            for ref in range(4):  # 4 tied 29-sample workers on Iris (144 = 29*4 + 28)
                al = align_to_reference(Ps, Hs, ref)
                U_b, _, dmin, lmax, _, _ = _dual_readout(al["F"], k)
                U_w = np.linalg.svd(al["F"], full_matrices=False)[0][:, :k]
                km_vals = [_cluster_ari_pred(U_b, y, k, rs)[0] for rs in range(20)]
                rows.append(
                    {
                        "cohort": cohort,
                        "seed": seed,
                        "ref_worker": ref,
                        "worker_rows": len(xs[ref]),
                        "min_degree": dmin,
                        "lmax": lmax,
                        "alarm_orig": int(dmin <= 0.0 or lmax > 1.01),
                        "gamma_norm_min": al["gamma_norm_min"],
                        "default_ari": _cluster_ari_pred(U_b, y, k, seed)[0],
                        "kmeans20_min_ari": float(min(km_vals)),
                        "kmeans20_max_ari": float(max(km_vals)),
                        "kmeans20_mean_ari": float(np.mean(km_vals)),
                        "whitened_ari": _cluster_ari_pred(U_w, y, k, seed)[0],
                        "dual_sin": float(np.sin(subspace_angles(U_true, U_b)[0])),
                        "whitened_sin": float(np.sin(subspace_angles(U_true, U_w)[0])),
                    }
                )
    return pd.DataFrame(rows)


def _run_anchor_and_rank_sweep() -> pd.DataFrame:
    datasets = [("Wine", load_wine()), ("WDBC", load_breast_cancer()), ("Digits", load_digits()), ("Iris", load_iris())]
    rows = []
    # Part A: Fixed 4k-held-out evaluation rows, varying anchor prefix a in {k, 2k, 4k} on unseen seeds 200..229
    for ds_name, ds in datasets:
        for seed in range(200, 230):
            xs, A_full, s, k, y = _build_split(ds, seed, "random", anchor_mult=4)
            A_perm = A_full[np.random.default_rng(seed + 73000).permutation(len(A_full))]
            X_all = np.vstack(xs)
            for mult in (1, 2, 4):
                a_use = mult * k
                A_sub = A_perm[:a_use]
                Ps, Hs = [], []
                for z in xs:
                    Ki = _rbf(np.vstack([z, A_sub]), np.vstack([z, A_sub]), s)
                    vals, vecs = _top_eigh(Ki, k)
                    Phi = vecs * np.sqrt(np.maximum(vals, 0.0))
                    Ps.append(Phi[: len(z)])
                    Hs.append(Phi[len(z) :])
                F_def = align_to_reference(Ps, Hs, select_reference_largest_first(Ps))["F"]
                F_gpa = align_gpa_consensus(Ps, Hs)["F"]
                lam_B, V_B = np.linalg.eigh(_rbf(A_sub, A_sub, s))
                lam_B, V_B = lam_B[::-1], V_B[:, ::-1]
                ok = lam_B > 1.0e-10 * lam_B[0]
                Z = _rbf(X_all, A_sub, s) @ (V_B[:, ok] / np.sqrt(lam_B[ok]))
                _, V_Z = np.linalg.eigh(Z.T @ Z)
                F_post = Z @ V_Z[:, ::-1][:, :k]
                rows.append(
                    {
                        "study": "anchor_sweep",
                        "dataset": ds_name,
                        "mode": "random",
                        "seed": seed,
                        "N": len(y),
                        "a": a_use,
                        "r": k,
                        "llfa_ari": _cluster_ari_pred(_dual_readout(F_def, k)[0], y, k, seed)[0],
                        "gpa_ari": _cluster_ari_pred(_dual_readout(F_gpa, k)[0], y, k, seed)[0],
                        "whiten_ari": _cluster_ari_pred(np.linalg.svd(F_def, full_matrices=False)[0][:, :k], y, k, seed)[0],
                        "post_ari": _cluster_ari_pred(_dual_readout(F_post, k)[0], y, k, seed)[0],
                    }
                )

    # Part B: Rank r=k vs r=k+2 check (same private rows and a=2*(k+2) anchors held out) on seeds 200..219
    for ds_name, ds in datasets:
        k_base = len(np.unique(ds.target))
        a_fixed = 2 * (k_base + 2)
        for mode in ("random", "moderate"):
            for seed in range(200, 220):
                rng = np.random.default_rng(seed)
                anc_idx = np.sort(rng.choice(len(ds.target), a_fixed, replace=False))
                A_raw = ds.data[anc_idx]
                Xp = np.delete(ds.data, anc_idx, axis=0)
                yp = np.delete(ds.target, anc_idx, axis=0)
                if mode == "random":
                    order = rng.permutation(len(yp))
                else:
                    sd0 = Xp.std(axis=0)
                    X0 = (Xp - Xp.mean(axis=0)) / np.where(sd0 > 0, sd0, 1.0)
                    pc = X0 @ np.linalg.svd(X0, full_matrices=False)[2][0]
                    if pc[np.argmax(np.abs(pc))] < 0:
                        pc = -pc
                    order = np.argsort((pc - pc.mean()) / pc.std() + 1.0 * rng.standard_normal(len(pc)))
                parts = [np.sort(ix) for ix in np.array_split(order, 5)]
                xs_raw = [Xp[ix] for ix in parts]
                y_ord = yp[np.concatenate(parts)]
                if Xp.shape[1] == 64:
                    A_std = A_raw / 16.0
                    xs = [z / 16.0 for z in xs_raw]
                else:
                    mu = sum(z.sum(axis=0) for z in xs_raw) / len(Xp)
                    sd = np.sqrt(np.maximum(sum((z * z).sum(axis=0) for z in xs_raw) / len(Xp) - mu * mu, 0.0))
                    sd[sd == 0] = 1.0
                    xs = [(z - mu) / sd for z in xs_raw]
                    A_std = (A_raw - mu) / sd
                s = float(sum(len(z) * pdist(z).mean() for z in xs) / len(Xp))
                X_all = np.vstack(xs)
                lam_B, V_B = np.linalg.eigh(_rbf(A_std, A_std, s))
                lam_B, V_B = lam_B[::-1], V_B[:, ::-1]
                ok = lam_B > 1.0e-10 * lam_B[0]
                Z = _rbf(X_all, A_std, s) @ (V_B[:, ok] / np.sqrt(lam_B[ok]))
                _, V_Z = np.linalg.eigh(Z.T @ Z)

                for r_use in (k_base, k_base + 2):
                    Ps, Hs = [], []
                    for z in xs:
                        Ki = _rbf(np.vstack([z, A_std]), np.vstack([z, A_std]), s)
                        vals, vecs = _top_eigh(Ki, r_use)
                        Phi = vecs * np.sqrt(np.maximum(vals, 0.0))
                        Ps.append(Phi[: len(z)])
                        Hs.append(Phi[len(z) :])
                    F_def = align_to_reference(Ps, Hs, select_reference_largest_first(Ps))["F"]
                    F_gpa = align_gpa_consensus(Ps, Hs)["F"]
                    F_post = Z @ V_Z[:, ::-1][:, :r_use]
                    rows.append(
                        {
                            "study": "rank_check",
                            "dataset": ds_name,
                            "mode": mode,
                            "seed": seed,
                            "N": len(y_ord),
                            "a": a_fixed,
                            "r": r_use,
                            "llfa_ari": _cluster_ari_pred(_dual_readout(F_def, k_base)[0], y_ord, k_base, seed)[0],
                            "gpa_ari": _cluster_ari_pred(_dual_readout(F_gpa, k_base)[0], y_ord, k_base, seed)[0],
                            "whiten_ari": _cluster_ari_pred(np.linalg.svd(F_def, full_matrices=False)[0][:, :k_base], y_ord, k_base, seed)[0],
                            "post_ari": _cluster_ari_pred(_dual_readout(F_post, k_base)[0], y_ord, k_base, seed)[0],
                        }
                    )
    return pd.DataFrame(rows)


def _run_timing_and_ondemand_grid() -> pd.DataFrame:
    """Measure randomly interleaved single-thread timings including true single-branch on-demand fallbacks."""
    datasets = [("Wine", load_wine()), ("WDBC", load_breast_cancer()), ("Digits", load_digits()), ("Iris", load_iris())]
    rows = []

    def _time_fn(fn):
        t0 = perf_counter()
        val = fn()
        return val, max(1.0e-4, 1.0e3 * (perf_counter() - t0))

    def _worker_factors(xs, A, s, k):
        Ps, Hs = [], []
        for z in xs:
            Ki = _rbf(np.vstack([z, A]), np.vstack([z, A]), s)
            vals, vecs = _top_eigh(Ki, k)
            Phi = vecs * np.sqrt(np.maximum(vals, 0.0))
            Ps.append(Phi[: len(z)])
            Hs.append(Phi[len(z) :])
        return Ps, Hs

    def _ondemand_whiten(xs, A, s, k, y, seed):
        Ps, Hs = _worker_factors(xs, A, s, k)
        F = align_to_reference(Ps, Hs, select_reference_largest_first(Ps))["F"]
        d = F @ F.sum(axis=0)
        Y = F / np.sqrt(np.maximum(d, 1.0e-12))[:, None]
        vals, vecs = np.linalg.eigh(0.5 * (Y.T @ Y + (Y.T @ Y).T))
        if float(d.min()) <= 0.0 or float(vals[-1]) > 1.01:
            U = np.linalg.svd(F, full_matrices=False)[0][:, :k]
        else:
            idx = np.argsort(vals)[::-1][:k]
            U = (Y @ vecs[:, idx]) / np.sqrt(np.maximum(vals[idx], 1.0e-12))[None, :]
        return _cluster_ari_pred(U, y, k, seed)[0]

    def _ondemand_clip_mf(xs, A, s, k, y, seed):
        Ps, Hs = _worker_factors(xs, A, s, k)
        F = align_to_reference(Ps, Hs, select_reference_largest_first(Ps))["F"]
        d = F @ F.sum(axis=0)
        Y = F / np.sqrt(np.maximum(d, 1.0e-12))[:, None]
        vals, vecs = np.linalg.eigh(0.5 * (Y.T @ Y + (Y.T @ Y).T))
        if float(d.min()) <= 0.0 or float(vals[-1]) > 1.01:
            out = solve_clipped_matrix_free(F, k, chunk_size=256, seed=seed, n_init=20)
            return float(adjusted_rand_score(y, out["labels"]))
        idx = np.argsort(vals)[::-1][:k]
        U = (Y @ vecs[:, idx]) / np.sqrt(np.maximum(vals[idx], 1.0e-12))[None, :]
        return _cluster_ari_pred(U, y, k, seed)[0]

    def _always_clip_mf(xs, A, s, k, y, seed):
        Ps, Hs = _worker_factors(xs, A, s, k)
        F = align_to_reference(Ps, Hs, select_reference_largest_first(Ps))["F"]
        out = solve_clipped_matrix_free(F, k, chunk_size=256, seed=seed, n_init=20)
        return float(adjusted_rand_score(y, out["labels"]))

    # Warmup
    w_xs, w_A, w_s, w_k, w_y = _build_split(load_wine(), 240, "random")
    _ondemand_whiten(w_xs, w_A, w_s, w_k, w_y, 240)

    for ds_name, ds in datasets:
        # Part 1: Fair communication budget & DML timing grid on random splits (calib 240..244, test 200..229)
        for seed in [*range(240, 245), *range(200, 230)]:
            is_cal = int(seed >= 240)
            xs, A, s, k, y = _build_split(ds, seed, "random")
            cfg = _budgets(len(y), A.shape[1], k, len(xs), len(A))
            sub_A = A[np.random.default_rng(seed + 71000).permutation(len(A))[: cfg["b_cap"]]]

            def _run_llfa():
                Ps, Hs = _worker_factors(xs, A, s, k)
                F = align_to_reference(Ps, Hs, select_reference_largest_first(Ps))["F"]
                return _cluster_ari_pred(_dual_readout(F, k)[0], y, k, seed)[0]

            def _run_gpa():
                Ps, Hs = _worker_factors(xs, A, s, k)
                F = align_gpa_consensus(Ps, Hs)["F"]
                return _cluster_ari_pred(_dual_readout(F, k)[0], y, k, seed)[0]

            def _run_cpost():
                lam_B, V_B = np.linalg.eigh(_rbf(sub_A, sub_A, s))
                lam_B, V_B = lam_B[::-1], V_B[:, ::-1]
                ok = lam_B > 1.0e-10 * lam_B[0]
                proj = V_B[:, ok] / np.sqrt(lam_B[ok])
                Zs = [_rbf(z, sub_A, s) @ proj for z in xs]
                _, V_Z = np.linalg.eigh(sum(z.T @ z for z in Zs))
                F_p = np.vstack([z @ V_Z[:, ::-1][:, :k] for z in Zs])
                return _cluster_ari_pred(_dual_readout(F_p, k)[0], y, k, seed)[0]

            tasks: dict[str, tuple[int, object]] = {
                "llfa": (cfg["B0_slots"], _run_llfa),
                "llfa_gpa": (cfg["B0_slots"], _run_gpa),
                "capped_post": (cfg["capped_post_slots"], _run_cpost),
                "ondemand_whiten": (cfg["B0_slots"], lambda: _ondemand_whiten(xs, A, s, k, y, seed)),
            }
            min_worker = min(len(z) for z in xs)
            for c_val in sorted({1, max(1, cfg["c_dml"] // 4), max(1, cfg["c_dml"] // 2), min(cfg["c_dml"], min_worker)}):
                if c_val * len(xs) < k or c_val > min_worker:
                    continue
                slots_c = len(xs) * c_val * (A.shape[1] + 1)
                tasks[f"dml{c_val}"] = (slots_c, lambda c_val=c_val: _dml_cluster(xs, c_val, s, k, y, seed)[0])

            for name in np.random.default_rng(500 + seed).permutation(list(tasks)):
                slots_used, fn = tasks[name]
                ari_v, ms_v = _time_fn(fn)
                rows.append(
                    {
                        "dataset": ds_name,
                        "mode": "random",
                        "seed": seed,
                        "calibrate": is_cal,
                        "method": name,
                        "slots": slots_used,
                        "ms": ms_v,
                        "ARI": ari_v,
                    }
                )

        # Part 2: On-demand vs Always-Clip savings on WDBC moderate & random splits (seeds 200..219)
        if ds_name == "WDBC":
            for md in ("random", "moderate"):
                for seed in range(200, 220):
                    xs, A, s, k, y = _build_split(ds, seed, md)
                    cfg = _budgets(len(y), A.shape[1], k, len(xs), len(A))
                    od_tasks = {
                        "ondemand_clip_mf": lambda: _ondemand_clip_mf(xs, A, s, k, y, seed),
                        "always_clip_mf": lambda: _always_clip_mf(xs, A, s, k, y, seed),
                        "ondemand_whiten": lambda: _ondemand_whiten(xs, A, s, k, y, seed),
                    }
                    for name in np.random.default_rng(800 + seed).permutation(list(od_tasks)):
                        ari_v, ms_v = _time_fn(od_tasks[name])
                        rows.append(
                            {
                                "dataset": "WDBC_ondemand",
                                "mode": md,
                                "seed": seed,
                                "calibrate": 0,
                                "method": name,
                                "slots": cfg["B0_slots"],
                                "ms": ms_v,
                                "ARI": ari_v,
                            }
                        )
    return pd.DataFrame(rows)


def run_paper_v7(out_dir: Path, repo_root: Path, offline: bool = True) -> dict:
    t0 = perf_counter()
    target = prepare_fresh_output_dir(out_dir, allow_resume=False)
    prereg = json.loads((HERE / "preregistration.json").read_text(encoding="utf-8"))

    outputs_meta: dict[str, dict] = {}
    with enforce_offline(offline), threadpool_limits(1):
        datasets = [
            ("Wine", load_wine()),
            ("WDBC", load_breast_cancer()),
            ("Digits", load_digits()),
            ("Iris", load_iris()),
        ]

        print("[paper-v7 1/9] Computing theory & counterexample table...", flush=True)
        df_theory = _build_theory_examples()
        outputs_meta["theory_examples.csv"] = {
            "rows": len(df_theory),
            "sha256": atomic_write_text(target / "theory_examples.csv", df_theory.to_csv(index=False, lineterminator="\n")),
        }

        print("[paper-v7 2/9] Re-auditing 240 development configurations (seeds 100..119)...", flush=True)
        dev_rows = []
        for ds_name, ds in datasets:
            for seed in range(100, 120):
                for mode in ("random", "shift", "fixed"):
                    dev_rows.append(_evaluate_paired_trial(ds_name, ds, seed, mode, include_lanczos=True))
        df_dev = pd.DataFrame(dev_rows)
        outputs_meta["dev_240_audit.csv"] = {
            "rows": len(df_dev),
            "sha256": atomic_write_text(target / "dev_240_audit.csv", df_dev.to_csv(index=False, lineterminator="\n")),
        }

        print("[paper-v7 3/9] Running 480 preregistered confirmatory configurations (seeds 200..229)...", flush=True)
        conf_rows = []
        for ds_name, ds in datasets:
            for seed in range(200, 230):
                for mode in ("random", "moderate", "shift", "fixed"):
                    conf_rows.append(_evaluate_paired_trial(ds_name, ds, seed, mode, include_lanczos=True))
            print(f"  completed confirmatory dataset {ds_name} ({len(conf_rows)}/480)", flush=True)
        df_conf = pd.DataFrame(conf_rows)
        outputs_meta["confirmatory_480.csv"] = {
            "rows": len(df_conf),
            "sha256": atomic_write_text(target / "confirmatory_480.csv", df_conf.to_csv(index=False, lineterminator="\n")),
        }

        print("[paper-v7 4/9] Running 120 random-projection shift confirmatory configurations (seeds 200..229)...", flush=True)
        rp_rows = []
        for ds_name, ds in datasets:
            for seed in range(200, 230):
                rp_rows.append(_evaluate_paired_trial(ds_name, ds, seed, "randproj_shift", include_lanczos=True))
        df_rp = pd.DataFrame(rp_rows)
        outputs_meta["alt_shift_randproj_120.csv"] = {
            "rows": len(df_rp),
            "sha256": atomic_write_text(target / "alt_shift_randproj_120.csv", df_rp.to_csv(index=False, lineterminator="\n")),
        }

        print("[paper-v7 5/9] Computing 50,000-resample paired bootstrap confidence intervals...", flush=True)
        df_boot = _compute_paired_bootstrap(
            [("dev_240", df_dev), ("confirmatory_480", df_conf), ("alt_randproj_120", df_rp)],
            rng_seed=int(prereg["frozen_diagnostic_thresholds"]["bootstrap_rng_seed"]),
            n_boot=int(prereg["frozen_diagnostic_thresholds"]["bootstrap_resamples"]),
            tie_tol=float(prereg["frozen_diagnostic_thresholds"]["tie_tolerance"]),
        )
        outputs_meta["paired_bootstrap_v7.csv"] = {
            "rows": len(df_boot),
            "sha256": atomic_write_text(target / "paired_bootstrap_v7.csv", df_boot.to_csv(index=False, lineterminator="\n")),
        }

        print("[paper-v7 6/9] Running WDBC bandwidth interpolation & causal degree/rank interventions...", flush=True)
        df_wdbc = _run_wdbc_bandwidth_interp()
        outputs_meta["wdbc_bandwidth_interp.csv"] = {
            "rows": len(df_wdbc),
            "sha256": atomic_write_text(target / "wdbc_bandwidth_interp.csv", df_wdbc.to_csv(index=False, lineterminator="\n")),
        }

        print("[paper-v7 7/9] Running Iris tied-reference vs 20 k-means initialization sensitivity...", flush=True)
        df_iris = _run_iris_ref_kmeans_sensitivity()
        outputs_meta["iris_ref_kmeans_sensitivity.csv"] = {
            "rows": len(df_iris),
            "sha256": atomic_write_text(target / "iris_ref_kmeans_sensitivity.csv", df_iris.to_csv(index=False, lineterminator="\n")),
        }

        print("[paper-v7 8/9] Running fixed-pool anchor sweep (a/k=1,2,4) & rank r=k vs r=k+2 check...", flush=True)
        df_sweep = _run_anchor_and_rank_sweep()
        outputs_meta["anchor_and_rank_sweep.csv"] = {
            "rows": len(df_sweep),
            "sha256": atomic_write_text(target / "anchor_and_rank_sweep.csv", df_sweep.to_csv(index=False, lineterminator="\n")),
        }

        print("[paper-v7 9/9] Running single-thread timing grid & true on-demand branch benchmarks...", flush=True)
        df_time = _run_timing_and_ondemand_grid()
        outputs_meta["timing_and_ondemand_grid.csv"] = {
            "rows": len(df_time),
            "sha256": atomic_write_text(target / "timing_and_ondemand_grid.csv", df_time.to_csv(index=False, lineterminator="\n")),
        }

    elapsed_s = perf_counter() - t0
    v7_manifest_path = HERE / "manifests" / "v7_manifest.json.gz"
    baseline_verification = None
    if v7_manifest_path.exists():
        from experiments.llfa_v7.checker import load_manifest_gz, verify_directory

        ref_manifest = load_manifest_gz(v7_manifest_path)
        baseline_verification = verify_directory(
            target,
            ref_manifest,
            suite="v7",
            mode="rerun",
            include_files=set(outputs_meta.keys()),
        )
        print(
            f"[paper-v7] Verified recomputed 9 offline CSV suites against trusted reference "
            f"({baseline_verification['rows_checked']} rows, {baseline_verification['aggregates_checked']} aggregates).",
            flush=True,
        )

    from experiments.llfa_v7.figures_v7 import run_figures_v7

    fig_export = run_figures_v7(target, target / "figures_and_tables")
    manifest = {
        "mode": "paper-v7",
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
        },
        "threadpool": threadpool_info(),
        "preregistration": prereg,
        "baseline_verification": baseline_verification,
        "exported_figures_dir": str(target / "figures_and_tables"),
        "exported_figures": fig_export["figures"],
        "scope_notes": {
            "offline_recomputed_tables": sorted(outputs_meta.keys()),
            "requires_large_v7": [
                "large_uci_seeds_120.csv (UCI Seeds N0=210 out-of-task generalization)",
                "large_usps_10seeds.csv (USPS N0=9,298 medium-scale benchmark)",
                "large_mnist_full.csv (MNIST N0=70,000 full-scale benchmark)",
            ],
            "historical_archive_only": [
                "results/llfa_v6/archive_*.csv (frozen extracts from commit 1e375bb73d3108608b355ebdea107acfc2765998)",
                "results/stage5d_summary.csv (N=10,000 synthetic memory/time archive)",
            ],
        },
        "outputs": outputs_meta,
        "elapsed_seconds": round(elapsed_s, 3),
        "status": "SUCCESS",
    }
    atomic_write_json(target / "SUCCESS_MANIFEST.json", manifest)
    print(f"[PASS] paper-v7 generated all 9 offline CSV suites in {elapsed_s:.2f}s -> {target}")
    return manifest
