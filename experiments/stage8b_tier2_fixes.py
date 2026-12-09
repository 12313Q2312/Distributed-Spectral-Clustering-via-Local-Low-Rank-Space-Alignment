"""Stage 8b (Tier 1 & Tier 2 upgrades):
1. Matrix-free chunked LinearOperator clipped solver verification & memory benchmark.
2. Tightened Proposition 3 kernel error bounds replacing tau_i with tau_{i,XA} = ||P_i H_i^T - C_i||_2.
3. USPS Nystrom (same rank r=10) landmark budget sweep a in {20, 50, 100}.

Usage:
  python -u -m experiments.stage8b_tier2_fixes
  python -u -m experiments.stage8b_tier2_fixes --only-tests
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
from pathlib import Path
import tempfile
import time
import tracemalloc
import warnings

import numpy as np
import scipy
from scipy.linalg import subspace_angles
import sklearn

from experiments import stage7_review_rebuttal as s7
from src.baselines import nystrom_sc
from src.data import (
    make_concentric_circles,
    make_gaussian_blobs,
    make_two_moons,
    sample_anchors,
    split_data,
)
from src.kernels import estimate_global_sigma, gaussian_kernel
from src.metrics import aggregate_runs, clustering_scores
from src.proposed import (
    procrustes_align,
    proposed_fit,
    server_sc_dual,
    server_sc_explicit,
    solve_clipped_matrix_free,
)
from src.real_data import load_real_dataset, prepare_real_distributed_case

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "stage8b_tier2"
SEED_SYNTH = 2026


def _subspace_proj_diff(U1: np.ndarray, U2: np.ndarray) -> float:
    Q1, _ = np.linalg.qr(U1)
    Q2, _ = np.linalg.qr(U2)
    return float(np.linalg.norm(Q1 @ Q1.T - Q2 @ Q2.T, ord=2))


def _measure_solver_memory_and_time(fn, *args, **kwargs):
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        out = fn(*args, **kwargs)
        dt_ms = 1000.0 * (time.perf_counter() - t0)
        peak_bytes = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return out, dt_ms, peak_bytes / (1024.0 * 1024.0)


# ---------------------------------------------------------------------------
# Task 1: Matrix-Free Chunked LinearOperator Clipped Solver Verification
# ---------------------------------------------------------------------------
def run_task1_matrix_free_verification(fast_only: bool = False):
    print("=" * 96)
    print("[Task 1] Verifying solve_clipped_matrix_free equivalence (<1e-12) & peak memory...")

    repeats = 3 if fast_only else 10
    anchor_modes = ("random",) if fast_only else ("random", "missing_cluster")
    N_m, K_m, m_m, r_m, a_m = 500, 2, 2, 12, 24

    manifolds = [
        (
            "TwoMoons",
            lambda rng: make_two_moons(N_m, noise=0.07, rng=rng),
            lambda rng: make_two_moons(400, noise=0.07, rng=rng),
        ),
        (
            "ConcentricCircles",
            lambda rng: make_concentric_circles(N_m, factor=0.45, noise=0.05, rng=rng),
            lambda rng: make_concentric_circles(400, factor=0.45, noise=0.05, rng=rng),
        ),
    ]

    equiv_rows = []
    max_eig_diff = 0.0
    max_sub_diff = 0.0
    max_deg_diff = 0.0

    for mname, gen_main, gen_pool in manifolds:
        for amode in anchor_modes:
            for rep in range(repeats):
                rng = np.random.default_rng(SEED_SYNTH + rep)
                X, y = gen_main(rng)
                Xp, yp = gen_pool(rng)
                dd = split_data(X, y, m_m, mode="balanced", rng=rng)
                A, _ = sample_anchors(Xp, yp, a_m, mode=amode, missing_cluster=0, rng=rng)
                sigma, _ = estimate_global_sigma(dd.X_list, sigma_scale=0.15, rng=rng)
                yt = dd.y_global_order

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fit = proposed_fit(dd, A, sigma, r_m, use_procrustes=True)
                    F = fit["Phi_hat"]
                    out_exp = server_sc_explicit(F, K_m, clip_zero=True, seed=rep, n_init=20)
                    out_mf = solve_clipped_matrix_free(F, K_m, chunk_size=256, seed=rep, n_init=20)

                eig_diff = float(np.max(np.abs(out_exp["eigvals"] - out_mf["eigvals"])))
                sub_diff = _subspace_proj_diff(out_exp["U"], out_mf["U"])
                deg_diff = float(np.max(np.abs(out_exp["d"] - out_mf["d"])))
                ari_exp = clustering_scores(yt, out_exp["labels"])["ARI"]
                ari_mf = clustering_scores(yt, out_mf["labels"])["ARI"]
                label_ari = clustering_scores(out_exp["labels"], out_mf["labels"])["ARI"]

                assert eig_diff < 1e-12, f"{mname}/{amode}/rep={rep} eig_diff={eig_diff:.3e} >= 1e-12"
                assert sub_diff < 1e-12, f"{mname}/{amode}/rep={rep} sub_diff={sub_diff:.3e} >= 1e-12"
                assert deg_diff < 1e-12, f"{mname}/{amode}/rep={rep} deg_diff={deg_diff:.3e} >= 1e-12"
                assert abs(ari_exp - ari_mf) < 1e-15 and label_ari == 1.0, (
                    f"{mname}/{amode}/rep={rep} ARI mismatch: exp={ari_exp}, mf={ari_mf}, cross={label_ari}"
                )

                max_eig_diff = max(max_eig_diff, eig_diff)
                max_sub_diff = max(max_sub_diff, sub_diff)
                max_deg_diff = max(max_deg_diff, deg_diff)

                equiv_rows.append({
                    "record_type": "manifold_equivalence",
                    "case": f"{mname}_{amode}",
                    "seed": rep,
                    "N": N_m,
                    "r": r_m,
                    "k": K_m,
                    "chunk_size": 256,
                    "eig_max_diff": eig_diff,
                    "subspace_diff": sub_diff,
                    "degree_max_diff": deg_diff,
                    "ARI_explicit": ari_exp,
                    "ARI_matrix_free": ari_mf,
                    "label_match_ARI": label_ari,
                    "peak_mb_explicit": np.nan,
                    "peak_mb_matrix_free": np.nan,
                    "mem_reduction_x": np.nan,
                    "time_ms_explicit": np.nan,
                    "time_ms_matrix_free": np.nan,
                })

    print(
        f"  [PASSED] Non-convex manifolds ({len(equiv_rows)} runs): "
        f"max |eig_diff| = {max_eig_diff:.3e}, max ||P_mf - P_exp||_2 = {max_sub_diff:.3e}, "
        f"ARI match = {len(equiv_rows)}/{len(equiv_rows)} (100%)"
    )

    # Peak memory profiling via tracemalloc:
    # 1) Synthetic N = 5,000 (narrow bandwidth s = 0.25 with negative side-lobes)
    rng5k = np.random.default_rng(SEED_SYNTH)
    X5k, y5k, c5k = make_gaussian_blobs(5000, 3, d=2, cluster_std=2.2, rng=rng5k)
    Xp5k, yp5k, _ = make_gaussian_blobs(500, 3, d=2, cluster_std=2.2, centers=c5k, rng=rng5k)
    dd5k = split_data(X5k, y5k, m=5, mode="balanced", rng=rng5k)
    A5k, _ = sample_anchors(Xp5k, yp5k, 10, mode="random", rng=rng5k)
    sig5k, _ = estimate_global_sigma(dd5k.X_list, sigma_scale=0.25, rng=rng5k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        F5k = proposed_fit(dd5k, A5k, sig5k, r=3, use_procrustes=True)["Phi_hat"]
        # Warmup eigsh / KMeans imports before tracemalloc measurement
        _ = solve_clipped_matrix_free(F5k[:120], 3, chunk_size=64, seed=0, n_init=2)
        _ = server_sc_explicit(F5k[:120], 3, clip_zero=True, seed=0, n_init=2)

        out5k_mf, t5k_mf, mem5k_mf = _measure_solver_memory_and_time(
            solve_clipped_matrix_free, F5k, 3, chunk_size=256, seed=0, n_init=20
        )
        out5k_exp, t5k_exp, mem5k_exp = _measure_solver_memory_and_time(
            server_sc_explicit, F5k, 3, clip_zero=True, seed=0, n_init=20
        )

    eig5k_diff = float(np.max(np.abs(out5k_exp["eigvals"] - out5k_mf["eigvals"])))
    sub5k_diff = _subspace_proj_diff(out5k_exp["U"], out5k_mf["U"])
    ari5k_exp = clustering_scores(dd5k.y_global_order, out5k_exp["labels"])["ARI"]
    ari5k_mf = clustering_scores(dd5k.y_global_order, out5k_mf["labels"])["ARI"]
    lbl5k_ari = clustering_scores(out5k_exp["labels"], out5k_mf["labels"])["ARI"]

    assert eig5k_diff < 1e-12 and sub5k_diff < 1e-12, f"N=5000 diff: eig={eig5k_diff}, sub={sub5k_diff}"
    assert mem5k_mf < 25.0 and mem5k_exp > 350.0, (
        f"Unexpected memory at N=5000: mf={mem5k_mf:.2f} MB, exp={mem5k_exp:.2f} MB"
    )
    print(
        f"  [PASSED] N=5,000 memory profile: Matrix-Free = {mem5k_mf:.2f} MB ({t5k_mf:.1f} ms) vs. "
        f"Explicit = {mem5k_exp:.2f} MB ({t5k_exp:.1f} ms) -> {mem5k_exp / mem5k_mf:.1f}x RAM reduction "
        f"(eig_diff={eig5k_diff:.2e}, sub_diff={sub5k_diff:.2e})"
    )

    mem_rows = [{
        "record_type": "memory_benchmark",
        "case": "Synthetic_N5000_s0.25",
        "seed": 0,
        "N": 5000,
        "r": 3,
        "k": 3,
        "chunk_size": 256,
        "eig_max_diff": eig5k_diff,
        "subspace_diff": sub5k_diff,
        "degree_max_diff": float(np.max(np.abs(out5k_exp["d"] - out5k_mf["d"]))),
        "ARI_explicit": ari5k_exp,
        "ARI_matrix_free": ari5k_mf,
        "label_match_ARI": lbl5k_ari,
        "peak_mb_explicit": mem5k_exp,
        "peak_mb_matrix_free": mem5k_mf,
        "mem_reduction_x": mem5k_exp / mem5k_mf,
        "time_ms_explicit": t5k_exp,
        "time_ms_matrix_free": t5k_mf,
    }]

    if not fast_only:
        # 2) USPS (N = 9,278, feature_shift, s = 0.5, seed = 0 — alarmed dual-stress case!)
        dd_u, A_u, sig_u = s7.real_case("usps", 0, "feature_shift", 0.5, 10)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            F_u = proposed_fit(dd_u, A_u, sig_u, r=10, use_procrustes=True)["Phi_hat"]
            out_u_mf, t_u_mf, mem_u_mf = _measure_solver_memory_and_time(
                solve_clipped_matrix_free, F_u, 10, chunk_size=256, seed=0, n_init=20
            )
            out_u_exp, t_u_exp, mem_u_exp = _measure_solver_memory_and_time(
                server_sc_explicit, F_u, 10, clip_zero=True, seed=0, n_init=20
            )

        eig_u_diff = float(np.max(np.abs(out_u_exp["eigvals"] - out_u_mf["eigvals"])))
        sub_u_diff = _subspace_proj_diff(out_u_exp["U"], out_u_mf["U"])
        ari_u_exp = clustering_scores(dd_u.y_global_order, out_u_exp["labels"])["ARI"]
        ari_u_mf = clustering_scores(dd_u.y_global_order, out_u_mf["labels"])["ARI"]
        lbl_u_ari = clustering_scores(out_u_exp["labels"], out_u_mf["labels"])["ARI"]

        assert eig_u_diff < 1e-12 and sub_u_diff < 1e-12, f"USPS diff: eig={eig_u_diff}, sub={sub_u_diff}"
        assert mem_u_mf < 40.0 and mem_u_exp > 1200.0, (
            f"Unexpected memory on USPS: mf={mem_u_mf:.2f} MB, exp={mem_u_exp:.2f} MB"
        )
        print(
            f"  [PASSED] USPS (N=9,278, shift s=0.5, seed=0) memory profile: "
            f"Matrix-Free = {mem_u_mf:.2f} MB ({t_u_mf:.1f} ms) vs. "
            f"Explicit = {mem_u_exp:.2f} MB ({t_u_exp:.1f} ms) -> {mem_u_exp / mem_u_mf:.1f}x RAM reduction "
            f"(eig_diff={eig_u_diff:.2e}, sub_diff={sub_u_diff:.2e}, ARI={ari_u_mf:.4f})"
        )
        mem_rows.append({
            "record_type": "memory_benchmark",
            "case": "USPS_N9278_shift_s0.5",
            "seed": 0,
            "N": len(F_u),
            "r": 10,
            "k": 10,
            "chunk_size": 256,
            "eig_max_diff": eig_u_diff,
            "subspace_diff": sub_u_diff,
            "degree_max_diff": float(np.max(np.abs(out_u_exp["d"] - out_u_mf["d"]))),
            "ARI_explicit": ari_u_exp,
            "ARI_matrix_free": ari_u_mf,
            "label_match_ARI": lbl_u_ari,
            "peak_mb_explicit": mem_u_exp,
            "peak_mb_matrix_free": mem_u_mf,
            "mem_reduction_x": mem_u_exp / mem_u_mf,
            "time_ms_explicit": t_u_exp,
            "time_ms_matrix_free": t_u_mf,
        })

    return equiv_rows + mem_rows


# ---------------------------------------------------------------------------
# Task 2: Tightened Proposition 3 Kernel Error Bound (tau_{i,XA} vs tau_i)
# ---------------------------------------------------------------------------
def add_propagated_bounds(rows):
    """Reuse the measured degree term in xi, replacing only delta by Eq. (25)."""
    for row in rows:
        xi, bound, delta, d0, gap = (float(row[k]) for k in
                                     ("xi", "bound25_tight", "delta", "d0", "gap"))
        row["xi_prop"] = xi + (bound - delta) / d0
        row["certified_xi_prop_lt_g2"] = int(row["xi_prop"] < gap / 2)


def propagated_summary(rows):
    lines = [
        "### 表 4 补充 · 式 (25) 代入命题 4", "",
        r"保留实测度误差 $u$，用 $B_{25}$ 替换实测核误差 $\delta$。"
        r"按 $\xi_{\mathrm{prop}}=\xi+(B_{25}-\delta)/d_0$ 逐种子计算，"
        r"等价于 $B_{25}/d_0+\Vert W\Vert_2 u/d_0^2$。未通过充分条件不代表实际谱恢复失败。", "",
        "| 场景 | 种子数 | xi_prop 均值 | xi_prop 中位数 | xi_prop < g/2 |",
        "|---|---:|---:|---:|---:|",
    ]
    for case in dict.fromkeys(r["case"] for r in rows):
        sub = [r for r in rows if r["case"] == case]
        values = [float(r["xi_prop"]) for r in sub]
        passed = sum(int(r["certified_xi_prop_lt_g2"]) for r in sub)
        lines.append(f"| {case} | {len(sub)} | {np.mean(values):.3f} | "
                     f"{np.median(values):.3f} | {passed}/{len(sub)} |")
    return lines


def run_task2_tight_prop3_bounds():
    print("\n" + "=" * 96)
    print("[Task 2] Recomputing Proposition 3 kernel bounds with cross-block residual tau_{i,XA}...")

    norm2 = lambda mat: float(np.linalg.norm(mat, 2))
    cases = (
        ("三簇 (N=180, s=1.0)", 180, 1.0, 1.0),
        ("三簇 (N=180, s=0.5)", 180, 1.0, 0.5),
        ("重叠高斯 (N=450, s=0.5)", 450, 2.5, 0.5),
    )

    bound_rows = []
    for case_name, n, std, s in cases:
        for seed in s7.SEEDS:
            data, A, sigma = s7.synthetic_case(seed, n, std, s, 6, 2)
            all_x = np.vstack([*data.X_list, A])
            W_all = gaussian_kernel(all_x, all_x, sigma)
            vals, U = np.linalg.eigh(W_all)
            if vals[0] < -1e-12 * vals[-1]:
                raise ValueError("W_all is numerically indefinite")
            T = U * np.sqrt(np.maximum(vals, 0.0))
            Tx, Ta = T[:n], T[n:]
            local = np.split(Tx, np.cumsum(data.sizes)[:-1])

            bases, private, shared, tau_orig_list, tau_xa_list = [], [], [], [], []
            for idx_node, X_lat in enumerate(local):
                _, singular, Vt = np.linalg.svd(np.vstack([X_lat, Ta]), full_matrices=False)
                V = Vt[:3].T
                P_i = X_lat @ V
                H_i = Ta @ V
                C_i = X_lat @ Ta.T
                tau_orig = float(singular[3] ** 2)
                tau_xa = norm2(P_i @ H_i.T - C_i)
                assert tau_xa <= tau_orig + 1e-11, f"tau_xa={tau_xa} > tau_orig={tau_orig}"

                bases.append(V)
                private.append(P_i)
                shared.append(H_i)
                tau_orig_list.append(tau_orig)
                tau_xa_list.append(tau_xa)

            ref = int(np.argmax(data.sizes))
            aligned_x, aligned_a, _, _ = procrustes_align(private, shared, ref)
            F = np.vstack(aligned_x)
            Vb, B = bases[ref], shared[ref]
            beta = float(np.linalg.svd(B, compute_uv=False)[-1])
            if beta <= 0.0:
                raise ValueError("Proposition 3 requires full anchor column rank")

            Z = Tx @ Vb
            coverage = norm2(Tx - Z @ Vb.T) ** 2

            etas_orig, etas_tight = [], []
            nonref_tau_orig, nonref_tau_xa = [], []
            for i, X_lat in enumerate(local):
                e_i = norm2(aligned_a[i] - B)
                h_i = norm2((X_lat - (X_lat @ Vb) @ Vb.T) @ Ta.T)
                if i == ref:
                    eta_o, eta_t = 0.0, 0.0
                else:
                    eta_o = (norm2(private[i]) * e_i + tau_orig_list[i] + h_i) / beta
                    eta_t = (norm2(private[i]) * e_i + tau_xa_list[i] + h_i) / beta
                    nonref_tau_orig.append(tau_orig_list[i])
                    nonref_tau_xa.append(tau_xa_list[i])
                coord_err = norm2(aligned_x[i] - X_lat @ Vb)
                assert coord_err <= eta_t + 1e-9, f"Coord error {coord_err} > tight eta {eta_t}"
                assert eta_t <= eta_o + 1e-12
                etas_orig.append(eta_o)
                etas_tight.append(eta_t)

            eta_orig = float(np.linalg.norm(etas_orig))
            eta_tight = float(np.linalg.norm(etas_tight))
            norm_Z = norm2(Z)
            bound25_orig = coverage + (2.0 * norm_Z + eta_orig) * eta_orig
            bound25_tight = coverage + (2.0 * norm_Z + eta_tight) * eta_tight

            W = W_all[:n, :n]
            Wh = F @ F.T
            d, dh = W.sum(1), Wh.sum(1)
            d0 = float(min(d.min(), dh.min()))
            assert d0 > 1e-12
            S = W / np.sqrt(d[:, None] * d[None, :])
            Sh = Wh / np.sqrt(dh[:, None] * dh[None, :])
            delta = norm2(Wh - W)
            u = float(np.max(np.abs(dh - d)))
            xi = delta / d0 + norm2(W) * u / (d0 ** 2)
            spec_s, eigvec_s = np.linalg.eigh(S)
            _, eigvec_sh = np.linalg.eigh(Sh)
            gap = float(spec_s[-3] - spec_s[-4])
            sin_theta = float(np.sin(subspace_angles(eigvec_s[:, -3:], eigvec_sh[:, -3:])).max())
            actual_S_err = norm2(Sh - S)
            certified = int(xi < gap / 2.0)

            assert delta <= bound25_tight + 1e-9, f"delta={delta} > bound25_tight={bound25_tight}"
            assert bound25_tight <= bound25_orig + 1e-9
            assert actual_S_err <= xi + 1e-9

            bound_rows.append({
                "case": case_name,
                "seed": seed,
                "N": n,
                "s": s,
                "sigma": sigma,
                "ref": ref,
                "beta": beta,
                "tau_nonref_orig": float(np.mean(nonref_tau_orig)),
                "tau_nonref_XA": float(np.mean(nonref_tau_xa)),
                "coverage": coverage,
                "eta_orig": eta_orig,
                "eta_tight": eta_tight,
                "bound25_orig": bound25_orig,
                "bound25_tight": bound25_tight,
                "delta": delta,
                "u": u,
                "d0": d0,
                "gap": gap,
                "xi": xi,
                "actual_S_err": actual_S_err,
                "sinTheta_2": sin_theta,
                "certified_xi_lt_g2": certified,
            })

    for case_name, _, _, _ in cases:
        sub = [r for r in bound_rows if r["case"] == case_name]
        bo_m, bo_md = np.mean([r["bound25_orig"] for r in sub]), np.median([r["bound25_orig"] for r in sub])
        bt_m, bt_md = np.mean([r["bound25_tight"] for r in sub]), np.median([r["bound25_tight"] for r in sub])
        de_m, de_md = np.mean([r["delta"] for r in sub]), np.median([r["delta"] for r in sub])
        print(
            f"  - {case_name:<24} | old bound: {bo_m:8.2f} / {bo_md:7.2f} "
            f"-> tight bound: {bt_m:7.2f} / {bt_md:6.2f} | actual delta: {de_m:6.3f} / {de_md:6.3f}"
        )

    add_propagated_bounds(bound_rows)
    return bound_rows


# ---------------------------------------------------------------------------
# Task 3: USPS Nystrom (same rank r=10) Landmark Sweep a in {20, 50, 100}
# ---------------------------------------------------------------------------
def run_task3_usps_nystrom_sweep():
    print("\n" + "=" * 96)
    print("[Task 3] Running USPS Nystrom (same rank r=10) landmark sweep a in {20, 50, 100}...")

    spec = load_real_dataset("usps")
    K = spec.K
    r_proj = 10
    m_nodes = 5
    d_dim = spec.X.shape[1]
    a_grid = (20, 50, 100)

    # Warmup BLAS / KMeans before timing
    dd_w, A_w, _, _ = prepare_real_distributed_case(spec, m=m_nodes, a=20, partition="random", seed=0)
    _ = nystrom_sc(dd_w, K, 5.0, A_w, rank=r_proj, seed=0)

    per_seed_rows = []
    summary_rows = []

    for a_val in a_grid:
        seed_metrics = []
        for seed in s7.SEEDS:
            dd, A, _, _ = prepare_real_distributed_case(
                spec, m=m_nodes, a=a_val, partition="random", seed=seed
            )
            sigma, _ = estimate_global_sigma(
                dd.X_list, sigma_scale=1.0, weighted=True, rng=np.random.default_rng(10000 + seed)
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = nystrom_sc(dd, K, sigma, A, rank=r_proj, seed=seed)

            sc = clustering_scores(dd.y_global_order, out["labels"])
            cost = out["cost"]
            n_priv = int(sum(dd.sizes))
            rank_used = int(out["rank_used"])
            assert rank_used == r_proj, f"Expected rank_used={r_proj}, got {rank_used}"

            init_up = 2 * m_nodes
            init_mad = m_nodes * a_val * d_dim
            main_up = n_priv * rank_used
            main_down = m_nodes * a_val * rank_used
            assert cost.comm_floats == main_up + main_down

            rec = {
                "dataset": "usps",
                "method": f"Nystrom (same rank, r={r_proj}, a={a_val})",
                "seed": seed,
                "N0": len(spec.y),
                "N_priv": n_priv,
                "d": d_dim,
                "k": K,
                "m": m_nodes,
                "r": r_proj,
                "a": a_val,
                "sigma": sigma,
                "ACC": sc["ACC"],
                "ARI": sc["ARI"],
                "NMI": sc["NMI"],
                "init_upload_scalars": init_up,
                "init_anchor_down_mad": init_mad,
                "main_upload_scalars": main_up,
                "main_download_scalars": main_down,
                "total_comm_preinstalled": init_up + main_up + main_down,
                "total_comm_with_mad": init_up + init_mad + main_up + main_down,
                "t_worker_ms": 1000.0 * cost.max_worker_time,
                "t_server_ms": 1000.0 * cost.server_time,
                "t_parallel_ms": 1000.0 * cost.parallel_time,
            }
            per_seed_rows.append(rec)
            seed_metrics.append({
                "ACC": sc["ACC"],
                "ARI": sc["ARI"],
                "NMI": sc["NMI"],
                "t_worker_ms": rec["t_worker_ms"],
                "t_server_ms": rec["t_server_ms"],
                "t_parallel_ms": rec["t_parallel_ms"],
            })

        agg = aggregate_runs(seed_metrics)
        n_priv = per_seed_rows[-1]["N_priv"]
        raw_priv_scalars = n_priv * d_dim
        ref_raw_a20 = (len(spec.y) - 20) * d_dim  # 9278 * 256 = 2,375,168
        init_up = 2 * m_nodes
        init_mad = m_nodes * a_val * d_dim
        main_up = n_priv * r_proj
        main_down = m_nodes * a_val * r_proj

        srow = {
            "dataset": "usps",
            "method": f"Nystrom (same rank, r={r_proj})",
            "a": a_val,
            "r": r_proj,
            "m": m_nodes,
            "N0": len(spec.y),
            "N_priv": n_priv,
            "d": d_dim,
            "k": K,
            "ACC_mean": agg["ACC"][0],
            "ACC_std": agg["ACC"][1],
            "ARI_mean": agg["ARI"][0],
            "ARI_std": agg["ARI"][1],
            "NMI_mean": agg["NMI"][0],
            "NMI_std": agg["NMI"][1],
            "init_upload_scalars": init_up,
            "init_anchor_down_mad": init_mad,
            "main_upload_scalars": main_up,
            "main_upload_pct_vs_Npriv_d": 100.0 * main_up / raw_priv_scalars,
            "main_upload_pct_vs_ref2375k": 100.0 * main_up / ref_raw_a20,
            "main_download_scalars": main_down,
            "total_comm_preinstalled": init_up + main_up + main_down,
            "total_comm_with_mad": init_up + init_mad + main_up + main_down,
            "total_with_mad_pct_vs_ref2375k": 100.0 * (init_up + init_mad + main_up + main_down) / ref_raw_a20,
            "t_worker_ms": agg["t_worker_ms"][0],
            "t_server_ms": agg["t_server_ms"][0],
            "t_parallel_ms": agg["t_parallel_ms"][0],
        }
        summary_rows.append(srow)
        print(
            f"  - a={a_val:3d} (N={n_priv}) | ACC={srow['ACC_mean']:.4f}±{srow['ACC_std']:.4f} | "
            f"ARI={srow['ARI_mean']:.4f}±{srow['ARI_std']:.4f} | NMI={srow['NMI_mean']:.4f}±{srow['NMI_std']:.4f} | "
            f"up={main_up:,} down={main_down:,} mad={init_mad:,} | t={srow['t_parallel_ms']:.1f} ms"
        )

    # Verify a=20 matches Stage 6 historical CSV exactly
    s6_csv = ROOT / "results" / "stage6_real_datasets_refined.csv"
    with s6_csv.open("r", encoding="utf-8-sig", newline="") as f:
        s6_rows = list(csv.DictReader(f))
    s6_nys20 = next(
        r for r in s6_rows
        if r["dataset"] == "usps"
        and r["partition"] == "random"
        and float(r["sigma_scale"]) == 1.0
        and r["method"].startswith("Nyström(同秩")
    )
    assert abs(summary_rows[0]["ARI_mean"] - float(s6_nys20["ARI_mean"])) < 1e-12
    assert abs(summary_rows[0]["ACC_mean"] - float(s6_nys20["ACC_mean"])) < 1e-12
    print("  [PASSED] USPS a=20 matches Stage 6 historical CSV (< 1e-12)")

    return summary_rows, per_seed_rows


def build_summary_markdown(task1_rows, prop3_rows, nys_summary_rows) -> str:
    mf_equiv = [r for r in task1_rows if r["record_type"] == "manifold_equivalence"]
    mf_mem = [r for r in task1_rows if r["record_type"] == "memory_benchmark"]

    lines = [
        "# Stage 8b：第一、二梯队算法升级与审稿补测汇总",
        "",
        f"运行环境：NumPy {np.__version__}、SciPy {scipy.__version__}、scikit-learn {sklearn.__version__}（单线程 `OMP_NUM_THREADS=1`）。",
        "",
        "## 1. 分块流式 `LinearOperator` 无显式存储截零求解器（`solve_clipped_matrix_free`）",
        "",
        f"- **非凸流形数值等价性**（双月牙 + 同心圆，`random` & `missing_cluster`，共 {len(mf_equiv)} 组独立运行，`chunk_size=256`）：",
        f"  - 前 $k$ 大特征值最大绝对误差：`{max(r['eig_max_diff'] for r in mf_equiv):.3e}`（`< 1e-12`）",
        f"  - 谱子空间正交投影最大谱范数差：`{max(r['subspace_diff'] for r in mf_equiv):.3e}`（`< 1e-12`）",
        f"  - 截零度向量最大绝对误差：`{max(r['degree_max_diff'] for r in mf_equiv):.3e}`（`< 1e-12`）",
        f"  - 聚类标签与显式版本 A 截零一致性：`{sum(int(r['label_match_ARI'] == 1.0) for r in mf_equiv)}/{len(mf_equiv)}`（ARI 完全一致）",
        "",
        "### 峰值内存与耗时实测对比（`tracemalloc`）",
        "",
        "| 评测场景 | 样本数 $N$ | 秩 $r$ / 簇数 $k$ | 分块大小 $B$ | 显式版本 A 峰值内存 (MB) | 分块流式峰值内存 (MB) | 内存缩减倍数 | 特征值最大误差 | 子空间误差 | 显式 / 流式 ARI | 显式 / 流式耗时 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in mf_mem:
        lines.append(
            f"| `{r['case']}` | {r['N']:,} | {r['r']} / {r['k']} | {r['chunk_size']} | "
            f"{r['peak_mb_explicit']:.2f} | **{r['peak_mb_matrix_free']:.2f}** | "
            f"**{r['mem_reduction_x']:.1f}×** | `{r['eig_max_diff']:.2e}` | `{r['subspace_diff']:.2e}` | "
            f"{r['ARI_explicit']:.4f} / {r['ARI_matrix_free']:.4f} | "
            f"{r['time_ms_explicit']:.1f} / {r['time_ms_matrix_free']:.1f} |"
        )

    lines.extend([
        "",
        "## 2. 表 4 收紧版命题 3 核重构误差上界（跨块残差 $\\tau_{i,XA} = \\|P_i H_i^\\top - C_i\\|_2$）",
        "",
        "每格格式为 `均值 / 中位数`（10 个独立种子，`m=2, a=6, r=k=3`）。全部 30/30 次运行均满足实测 $\\delta \\le$ 收紧后式 (25) 上界。",
        "",
        "| 场景 | 参考锚点 $\\beta$ | 非参考节点原 $\\tau_i$ | 非参考节点跨块 $\\tau_{i,XA}$ | 原式 (25) 核上界 | **收紧后式 (25) 核上界** | 实测核误差 $\\delta$ | 命题 4 上界 $\\xi$ | 实测 $\\|\\sin\\Theta\\|_2$ | 满足 $\\xi < g/2$ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for case_name in dict.fromkeys(r["case"] for r in prop3_rows):
        sub = [r for r in prop3_rows if r["case"] == case_name]

        def _pm(col, fmt=".3f"):
            arr = [r[col] for r in sub]
            return f"{np.mean(arr):{fmt}} / {np.median(arr):{fmt}}"

        cert = sum(r["certified_xi_lt_g2"] for r in sub)
        lines.append(
            f"| {case_name} | {_pm('beta')} | {_pm('tau_nonref_orig')} | **{_pm('tau_nonref_XA')}** | "
            f"{_pm('bound25_orig', '.2f')} | **{_pm('bound25_tight', '.2f')}** | "
            f"{_pm('delta')} | {_pm('xi')} | {_pm('sinTheta_2')} | {cert}/10 |"
        )

    lines.extend([
        "",
        *propagated_summary(prop3_rows),
        "",
        "## 3. USPS 同秩 Nyström（$r=10$）共享地标数 $a \\in \\{20, 50, 100\\}$ 扫描对照",
        "",
        "严格遵循零重叠留出协议（$N_{\\text{priv}} = N_0 - a$，`m=5, s=1.0`，种子 `0..9`）。作为参照，同工况下 `LLSA (Variant B, r=10, a=20)` 为 `ACC = 0.700 ± 0.003`、`ARI = 0.588 ± 0.003`、`NMI = 0.654 ± 0.004`，主阶段上行 `93,780`（无主阶段下行，初始化锚点广播 `mad = 25,600`）。",
        "",
        "| 方法与地标数 $a$ | 评估样本数 $N$ | ACC (均值±SD) | ARI (均值±SD) | NMI (均值±SD) | 主阶段上行 | 主阶段下行 | 初始化锚点下发 $mad$ | 含 $mad$ 总通信量 | 模拟并行耗时 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in nys_summary_rows:
        lines.append(
            f"| `Nystrom (r=10, a={r['a']})` | {r['N_priv']:,} | "
            f"{r['ACC_mean']:.3f} ± {r['ACC_std']:.3f} | "
            f"{r['ARI_mean']:.3f} ± {r['ARI_std']:.3f} | "
            f"{r['NMI_mean']:.3f} ± {r['NMI_std']:.3f} | "
            f"{r['main_upload_scalars']:,} | {r['main_download_scalars']:,} | "
            f"{r['init_anchor_down_mad']:,} | {r['total_comm_with_mad']:,} | "
            f"{r['t_parallel_ms']:.1f} |"
        )

    return "\n".join(lines) + "\n"


def _atomic_write_csv(path: Path, rows: list[dict]):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only-tests",
        action="store_true",
        help="Run fast unit-test & memory verification only (for reproduce.py --mode verify).",
    )
    args = parser.parse_args()

    if args.only_tests:
        run_task1_matrix_free_verification(fast_only=True)
        return

    task1_rows = run_task1_matrix_free_verification(fast_only=False)
    prop3_rows = run_task2_tight_prop3_bounds()
    nys_summary_rows, nys_seed_rows = run_task3_usps_nystrom_sweep()

    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp_dir:
        tmp = Path(tmp_dir)
        _atomic_write_csv(tmp / "matrix_free_clipped_verification.csv", task1_rows)
        _atomic_write_csv(tmp / "prop3_tight_bounds.csv", prop3_rows)
        _atomic_write_csv(tmp / "usps_nystrom_sweep.csv", nys_summary_rows)
        _atomic_write_csv(tmp / "usps_nystrom_sweep_per_seed.csv", nys_seed_rows)
        summary_md = build_summary_markdown(task1_rows, prop3_rows, nys_summary_rows)
        (tmp / "summary.md").write_text(summary_md, encoding="utf-8")

        for fname in (
            "matrix_free_clipped_verification.csv",
            "prop3_tight_bounds.csv",
            "usps_nystrom_sweep.csv",
            "usps_nystrom_sweep_per_seed.csv",
            "summary.md",
        ):
            (tmp / fname).replace(OUT / fname)

    print("\n" + summary_md)


if __name__ == "__main__":
    main()
