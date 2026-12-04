"""
阶段 5b：难数据场景与失败边界压力测试。

包含四个独立实验模块（均固定随机种子重复 10 次，诚实汇报均值 ± 标准差与极端值）：
  【场景 1】重叠高斯簇 (N=450, K=3, std=2.5, m=2, σ×0.5)：集中式上界约 0.89，测 random vs missing_cluster
  【场景 2】非凸流形 (双月牙 Two Moons + 同心圆 Concentric Circles, N=500, K=2, m=2, σ×0.15)：
            先测弯曲流形截断秩 r ∈ {4, 8, 12} (a=2r)，再在稳健档位对比全方法；
            额外揭示尖锐流形核下的低秩 Gibbs 负旁瓣现象（特征值越界 >1.0），公平对比本文与 Nyström 在不截零 vs 截零下的表现。
  【场景 3】节点簇分布极度偏斜 (label_skew, Dirichlet α=0.3, N=450, K=3, m∈{2,3}, a=10)：
            重点对照本文 r=K=3 与略微过采样 r=K+2=5，检验参考节点缺簇时的退化与修复能力。
  【场景 4】失败边界探测 (高斯标杆 N=180, K=3, m=2, a=6, r=3，核宽从 σ×0.5 → σ×0.3 → σ×0.2 + 漏簇)：
            同时输出版本 B、版本 A(不截零/截零) ARI、K_hat 负边权占比与极小值、d.min()、
            Gamma[-2]/Gamma[0] (自由旋转风险) 与 Gamma[-1]/Gamma[0] (翻面风险)。

运行：python -u -m experiments.stage5b_hard_scenarios
产物：
  - results/stage5b_hard_scenarios.md
  - results/stage5b_summary.csv
  - results/stage5b_boundary_diag.csv
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import csv
from pathlib import Path
import warnings

import numpy as np

from src.data import (make_gaussian_blobs, make_two_moons,
                      make_concentric_circles, split_data, sample_anchors)
from src.kernels import estimate_global_sigma
from src.metrics import (clustering_scores, kernel_block_errors,
                         aggregate_runs, format_mean_std)
from src.baselines import centralized_sc, nystrom_sc, dml_sc
from src.proposed import proposed_fit, server_sc_explicit, server_sc_dual, proposed_sc


SEED = 2026
REPEATS = 10


def eval_standard_suite(dd, K, A, sigma, r, dml_c, rep, include_clipped=False):
    """在统一输入上评测标准方法组（非凸流形可选开启公平的截零对照）。"""
    yt = dd.y_global_order
    a = len(A)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        out = centralized_sc(dd, K, sigma, seed=rep)
        sc = clustering_scores(yt, out["labels"])
        c = out["cost"].as_dict()
        rows.append({"method": "集中式(上界)", **sc, "cross_err": 0.0,
                     "kernel_pairs": c["kernel_pairs"], "comm_floats": c["comm_floats"]})

        out_nl = nystrom_sc(dd, K, sigma, landmarks=A, rank=None, seed=rep)
        sc = clustering_scores(yt, out_nl["labels"])
        eb_nl = kernel_block_errors(dd.X_list, out_nl["Phi_list"], sigma)
        c_nl = out_nl["cost"].as_dict()
        rows.append({"method": f"Nyström(l={a})", **sc, "cross_err": eb_nl["cross"],
                     "kernel_pairs": c_nl["kernel_pairs"], "comm_floats": c_nl["comm_floats"]})

        out_nr = nystrom_sc(dd, K, sigma, landmarks=A, rank=r, seed=rep)
        sc = clustering_scores(yt, out_nr["labels"])
        eb_nr = kernel_block_errors(dd.X_list, out_nr["Phi_list"], sigma)
        c_nr = out_nr["cost"].as_dict()
        rows.append({"method": f"Nyström(秩{r})", **sc, "cross_err": eb_nr["cross"],
                     "kernel_pairs": c_nr["kernel_pairs"], "comm_floats": c_nr["comm_floats"]})

        if include_clipped:
            phi_nr = np.vstack(out_nr["Phi_list"])
            sc_nrc = clustering_scores(yt, server_sc_explicit(phi_nr, K, clip_zero=True, seed=rep)["labels"])
            rows.append({"method": f"Nyström(秩{r},截零)", **sc_nrc, "cross_err": eb_nr["cross"],
                         "kernel_pairs": c_nr["kernel_pairs"], "comm_floats": c_nr["comm_floats"]})

        out = dml_sc(dd, K, sigma, n_codewords=dml_c, seed=rep)
        sc = clustering_scores(yt, out["labels"])
        c = out["cost"].as_dict()
        rows.append({"method": f"DML(每节点{dml_c}点)", **sc, "cross_err": np.nan,
                     "kernel_pairs": c["kernel_pairs"], "comm_floats": c["comm_floats"]})

        out_p = proposed_sc(dd, K, A, sigma, r, version="B", use_procrustes=True, seed=rep)
        sc = clustering_scores(yt, out_p["labels"])
        eb_p = kernel_block_errors(dd.X_list, out_p["aligned_X_list"], sigma)
        c_p = out_p["cost"].as_dict()
        rows.append({"method": f"本文(有对齐,版本B,r={r})", **sc, "cross_err": eb_p["cross"],
                     "kernel_pairs": c_p["kernel_pairs"], "comm_floats": c_p["comm_floats"]})

        if include_clipped:
            out_pc = server_sc_explicit(out_p["Phi_hat"], K, clip_zero=True, seed=rep)
            sc_pc = clustering_scores(yt, out_pc["labels"])
            rows.append({"method": f"本文(有对齐,版本A截零,r={r})", **sc_pc, "cross_err": eb_p["cross"],
                         "kernel_pairs": c_p["kernel_pairs"], "comm_floats": c_p["comm_floats"]})

        out = proposed_sc(dd, K, A, sigma, r, version="B", use_procrustes=False, seed=rep)
        sc = clustering_scores(yt, out["labels"])
        eb = kernel_block_errors(dd.X_list, out["aligned_X_list"], sigma)
        c = out["cost"].as_dict()
        rows.append({"method": f"本文(无对齐,r={r})", **sc, "cross_err": eb["cross"],
                     "kernel_pairs": c["kernel_pairs"], "comm_floats": c["comm_floats"]})
    return rows


def fmt_err(ms):
    return "—" if np.isnan(ms[0]) else format_mean_std(ms, 3)


def summarize_and_print(tag, title, runs_by_method, method_order, summary_collector, md_lines):
    print(f"\n>>> {title}")
    print(f"{'方法':<26}{'ARI':>17}{'NMI':>17}{'跨节点误差':>17}{'相似度对数':>12}{'通信浮点':>10}")
    print("-" * 99)

    md_lines.append(f"### {title}")
    md_lines.append("")
    md_lines.append("| 方法 | ARI | NMI | 跨节点核重建误差 | 相似度计算对数 | 通信浮点数 |")
    md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")

    for mname in method_order:
        g = aggregate_runs(runs_by_method[mname])
        ari_s = format_mean_std(g["ARI"], 3)
        nmi_s = format_mean_std(g["NMI"], 3)
        ce_s = fmt_err(g["cross_err"])
        kp = int(round(g["kernel_pairs"][0]))
        cf = int(round(g["comm_floats"][0]))
        print(f"{mname:<26}{ari_s:>17}{nmi_s:>17}{ce_s:>17}{kp:>12d}{cf:>10d}")
        md_lines.append(f"| {mname} | {ari_s} | {nmi_s} | {ce_s} | {kp} | {cf} |")
        summary_collector.append({
            "scenario": tag, "title": title, "method": mname,
            "ARI_mean": g["ARI"][0], "ARI_std": g["ARI"][1],
            "NMI_mean": g["NMI"][0], "NMI_std": g["NMI"][1],
            "cross_err_mean": g["cross_err"][0], "cross_err_std": g["cross_err"][1],
            "kernel_pairs": kp, "comm_floats": cf,
        })
    md_lines.append("")


# ---------------------------------------------------------------------------
# 场景 1：重叠高斯簇
# ---------------------------------------------------------------------------
def run_scenario1_overlapping(summary_rows, md_lines):
    print("=" * 99)
    print("【场景 1】重叠高斯簇 (N=450, K=3, d=2, std=2.5, m=2, a=6, r=3, σ×0.5)")
    md_lines.extend(["## 场景 1：重叠高斯簇（Overlapping Gaussians）",
                     "- 参数：`N=450, K=3, d=2, cluster_std=2.5, m=2 (均衡 n_i=225), a=6, r=3, sigma_scale=0.5`。", ""])

    N1, K1, d1, m1, a1, r1 = 450, 3, 2, 2, 6, 3
    for mode in ("random", "missing_cluster"):
        by_m, order = {}, []
        for rep in range(REPEATS):
            rng = np.random.default_rng(SEED + rep)
            X, y, centers = make_gaussian_blobs(N1, K1, d=d1, cluster_std=2.5, rng=rng)
            Xp, yp, _ = make_gaussian_blobs(400, K1, d=d1, cluster_std=2.5, centers=centers, rng=rng)
            dd = split_data(X, y, m1, mode="balanced", rng=rng)
            A, _ = sample_anchors(Xp, yp, a1, mode=mode, missing_cluster=0, rng=rng)
            sigma, _ = estimate_global_sigma(dd.X_list, sigma_scale=0.5, rng=rng)
            for item in eval_standard_suite(dd, K1, A, sigma, r1, dml_c=20, rep=rep):
                mn = item.pop("method")
                if mn not in by_m:
                    by_m[mn] = []
                    order.append(mn)
                by_m[mn].append(item)
        summarize_and_print(f"S1_overlap_{mode}", f"重叠高斯簇 — 锚点模式: {mode}",
                            by_m, order, summary_rows, md_lines)


# ---------------------------------------------------------------------------
# 场景 2：非凸流形（双月牙 + 同心圆）
# ---------------------------------------------------------------------------
def run_scenario2_manifolds(summary_rows, md_lines):
    print("\n" + "=" * 99)
    print("【场景 2】非凸流形：双月牙 (Two Moons) 与 同心圆 (Concentric Circles), N=500, K=2, m=2, σ×0.15")
    md_lines.extend([
        "## 场景 2：非凸流形（Two Moons & Concentric Circles）",
        "- 参数：`N=500, K=2, d=2, m=2 (均衡 n_i=250), sigma_scale=0.15`；双月牙 `noise=0.07`，同心圆 `factor=0.45, noise=0.05`。",
        "- 关键现象：窄核宽下流形核矩阵约 40% 元素为低秩截断引起的 Gibbs 负旁瓣，导致未截零归一化图矩阵出现 `λ > 1.0` 的高频伪特征向量，挤占真实连通分量特征向量；开启 `clip_zero=True` 恢复非负图 Perron-Frobenius 性质后立即恢复高精度。",
        "",
    ])

    N2, K2, m2 = 500, 2, 2
    datasets = [
        ("双月牙(Moons)", lambda rng: make_two_moons(N2, noise=0.07, rng=rng),
         lambda rng: make_two_moons(400, noise=0.07, rng=rng)),
        ("同心圆(Circles)", lambda rng: make_concentric_circles(N2, factor=0.45, noise=0.05, rng=rng),
         lambda rng: make_concentric_circles(400, factor=0.45, noise=0.05, rng=rng)),
    ]

    # 2A：r ∈ {4, 8, 12} (a=2r) 截断秩扫描（同时看版本 B 与版本 A 截零）
    print("\n--- [2A] 弯曲流形截断秩探测 (r ∈ {4, 8, 12}, a = 2r, random 锚点) ---")
    md_lines.extend([
        "### 2A. 弯曲流形截断秩选择（`r ∈ {4, 8, 12}, a=2r, random`）",
        "",
        "| 流形数据 | 设置 | 集中式 ARI | 本文(版本B不截零) | 本文(版本A截零) | 同秩Nys(截零) | 本文跨节点误差 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for dname, gen_main, gen_pool in datasets:
        for r_try in (4, 8, 12):
            a_try = 2 * r_try
            recs = []
            for rep in range(REPEATS):
                rng = np.random.default_rng(SEED + rep)
                X, y = gen_main(rng)
                Xp, yp = gen_pool(rng)
                dd = split_data(X, y, m2, mode="balanced", rng=rng)
                A, _ = sample_anchors(Xp, yp, a_try, mode="random", rng=rng)
                sigma, _ = estimate_global_sigma(dd.X_list, sigma_scale=0.15, rng=rng)
                yt = dd.y_global_order
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    c_ari = clustering_scores(yt, centralized_sc(dd, K2, sigma, seed=rep)["labels"])["ARI"]
                    p_out = proposed_sc(dd, K2, A, sigma, r_try, version="B", use_procrustes=True, seed=rep)
                    pb_ari = clustering_scores(yt, p_out["labels"])["ARI"]
                    pc_ari = clustering_scores(yt, server_sc_explicit(p_out["Phi_hat"], K2, clip_zero=True, seed=rep)["labels"])["ARI"]
                    p_ce = kernel_block_errors(dd.X_list, p_out["aligned_X_list"], sigma)["cross"]
                    n_out = nystrom_sc(dd, K2, sigma, A, rank=r_try, seed=rep)
                    nc_ari = clustering_scores(yt, server_sc_explicit(np.vstack(n_out["Phi_list"]), K2, clip_zero=True, seed=rep)["labels"])["ARI"]
                recs.append({"c": c_ari, "pb": pb_ari, "pc": pc_ari, "nc": nc_ari, "ce": p_ce})
            g = aggregate_runs(recs)
            print(f"  {dname:<15} r={r_try:<2d},a={a_try:<2d} | 集中式 {format_mean_std(g['c'],3)} | "
                  f"本文B {format_mean_std(g['pb'],3)} | 本文A截零 {format_mean_std(g['pc'],3)} | "
                  f"同秩Nys截零 {format_mean_std(g['nc'],3)} | 跨节点误差 {format_mean_std(g['ce'],3)}")
            md_lines.append(
                f"| {dname} | `r={r_try}, a={a_try}` | {format_mean_std(g['c'],3)} | "
                f"{format_mean_std(g['pb'],3)} | {format_mean_std(g['pc'],3)} | "
                f"{format_mean_std(g['nc'],3)} | {format_mean_std(g['ce'],3)} |"
            )
    md_lines.append("")

    # 2B：固定稳健档 r=12, a=24 (及双月牙 r=8, a=16 在 2A 已给出；这里统一用两流形都稳的 r=12, a=24，DML 每节点 16 点 ≈ 15.6:1 压缩)
    r2, a2, dml_c2 = 12, 24, 16
    for dname, gen_main, gen_pool in datasets:
        for mode in ("random", "missing_cluster"):
            by_m, order = {}, []
            for rep in range(REPEATS):
                rng = np.random.default_rng(SEED + rep)
                X, y = gen_main(rng)
                Xp, yp = gen_pool(rng)
                dd = split_data(X, y, m2, mode="balanced", rng=rng)
                A, _ = sample_anchors(Xp, yp, a2, mode=mode, missing_cluster=0, rng=rng)
                sigma, _ = estimate_global_sigma(dd.X_list, sigma_scale=0.15, rng=rng)
                for item in eval_standard_suite(dd, K2, A, sigma, r2, dml_c=dml_c2,
                                                rep=rep, include_clipped=True):
                    mn = item.pop("method")
                    if mn not in by_m:
                        by_m[mn] = []
                        order.append(mn)
                    by_m[mn].append(item)
            summarize_and_print(f"S2_{dname}_{mode}",
                                f"{dname} (r={r2}, a={a2}) — 锚点模式: {mode}",
                                by_m, order, summary_rows, md_lines)


# ---------------------------------------------------------------------------
# 场景 3：节点簇分布极度偏斜 (label_skew, Dirichlet α=0.3)
# ---------------------------------------------------------------------------
def run_scenario3_label_skew(summary_rows, md_lines):
    print("\n" + "=" * 99)
    print("【场景 3】节点簇分布极度偏斜 (label_skew, α=0.3, N=450, K=3, std=1.5, a=10, σ×0.5)")
    md_lines.extend(["## 场景 3：节点簇分布极度偏斜（`label_skew`, Dirichlet `α=0.3`）",
                     "- 参数：`N=450, K=3, d=2, cluster_std=1.5, a=10 (random 锚点), sigma_scale=0.5`，对比 `r=K=3` 与过采样 `r=K+2=5`。", ""])

    N3, K3, d3, a3 = 450, 3, 2, 10
    for m3 in (2, 3):
        by_m, order = {}, []
        ref_zero_cnt, ref_lt5_cnt = 0, 0
        for rep in range(REPEATS):
            rng = np.random.default_rng(SEED + rep)
            X, y, centers = make_gaussian_blobs(N3, K3, d=d3, cluster_std=1.5, rng=rng)
            Xp, yp, _ = make_gaussian_blobs(400, K3, d=d3, cluster_std=1.5, centers=centers, rng=rng)
            dd = split_data(X, y, m3, mode="label_skew", dirichlet_alpha=0.3, min_size=15, rng=rng)
            A, _ = sample_anchors(Xp, yp, a3, mode="random", rng=rng)
            sigma, _ = estimate_global_sigma(dd.X_list, sigma_scale=0.5, rng=rng)
            yt = dd.y_global_order

            ref_idx = int(np.argmax(dd.sizes))
            ref_counts = np.bincount(dd.y_list[ref_idx], minlength=K3)
            if ref_counts.min() == 0:
                ref_zero_cnt += 1
            if ref_counts.min() < 5:
                ref_lt5_cnt += 1

            def add_res(mname, labels, phi_list, cost_obj):
                sc = clustering_scores(yt, labels)
                ce = (0.0 if mname == "集中式(上界)"
                      else (np.nan if phi_list is None
                            else kernel_block_errors(dd.X_list, phi_list, sigma)["cross"]))
                c = cost_obj.as_dict()
                if mname not in by_m:
                    by_m[mname] = []
                    order.append(mname)
                by_m[mname].append({**sc, "cross_err": ce,
                                    "kernel_pairs": c["kernel_pairs"], "comm_floats": c["comm_floats"]})

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                o = centralized_sc(dd, K3, sigma, seed=rep)
                add_res("集中式(上界)", o["labels"], None, o["cost"])

                o = nystrom_sc(dd, K3, sigma, A, rank=None, seed=rep)
                add_res(f"Nyström(l={a3})", o["labels"], o["Phi_list"], o["cost"])

                o = nystrom_sc(dd, K3, sigma, A, rank=3, seed=rep)
                add_res("Nyström(秩3)", o["labels"], o["Phi_list"], o["cost"])

                o = nystrom_sc(dd, K3, sigma, A, rank=5, seed=rep)
                add_res("Nyström(秩5)", o["labels"], o["Phi_list"], o["cost"])

                o = dml_sc(dd, K3, sigma, n_codewords=20, seed=rep)
                add_res("DML(每节点20点)", o["labels"], None, o["cost"])

                o = proposed_sc(dd, K3, A, sigma, r=3, version="B", use_procrustes=True, seed=rep)
                add_res("本文(有对齐,r=K=3)", o["labels"], o["aligned_X_list"], o["cost"])

                o = proposed_sc(dd, K3, A, sigma, r=5, version="B", use_procrustes=True, seed=rep)
                add_res("本文(有对齐,r=K+2=5)", o["labels"], o["aligned_X_list"], o["cost"])

        extra = f"(参考节点某簇样本=0 共 {ref_zero_cnt}/10 次，<5 共 {ref_lt5_cnt}/10 次)"
        summarize_and_print(f"S3_skew_m{m3}", f"label_skew (m={m3}, α=0.3) {extra}",
                            by_m, order, summary_rows, md_lines)


# ---------------------------------------------------------------------------
# 场景 4：失败边界探测 (极尖锐核 σ×0.5 → σ×0.3 → σ×0.2 + 漏簇)
# ---------------------------------------------------------------------------
def run_scenario4_boundary(md_lines):
    print("\n" + "=" * 99)
    print("【场景 4】失败边界探测：极尖锐核 (σ×0.5 → σ×0.3 → σ×0.2) × (stratified vs missing_cluster)")
    print("         固定标杆几何 N=180, K=3, d=2, m=2, a=6, r=3，重复 10 次")
    md_lines.extend([
        "## 场景 4：失败边界探测（极尖锐核 `σ×0.5 → σ×0.3 → σ×0.2` + 漏簇）",
        "- 参数：`N=180, K=3, d=2, cluster_std=1.0, m=2, a=6, r=3`，追踪核宽变尖锐时负边权、最小度与奇异值退化如何引发失效。",
        "",
        "| 核宽 | 锚点模式 | 集中式 ARI | 本文版本B ARI | 版本A(不截零) ARI | 版本A(截零) ARI | Nys(秩3) ARI | 负边占比(%) | 最深负值 | 最低 d.min | G[-2]/G[0] | G[-1]/G[0] | 版本B失手(<0.95) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    N4, K4, d4, m4, a4, r4 = 180, 3, 2, 2, 6, 3
    diag_rows = []

    hdr = (f"{'设置':<24}{'集中式':>14}{'版本B':>14}{'版本A(原)':>14}{'版本A(截0)':>14}"
           f"{'Nys秩3':>14}{'负边%':>9}{'最深负':>9}{'最低d':>8}{'G-2/G0':>9}{'G-1/G0':>10}{'失手':>6}")
    print(hdr)
    print("-" * len(hdr))

    for scale in (0.5, 0.3, 0.2, 0.12):
        for mode in ("stratified", "missing_cluster"):
            num_recs = []
            fail_cnt = 0
            for rep in range(REPEATS):
                rng = np.random.default_rng(SEED + rep)
                X, y, centers = make_gaussian_blobs(N4, K4, d=d4, cluster_std=1.0, rng=rng)
                Xp, yp, _ = make_gaussian_blobs(300, K4, d=d4, cluster_std=1.0, centers=centers, rng=rng)
                dd = split_data(X, y, m4, mode="balanced", rng=rng)
                A, _ = sample_anchors(Xp, yp, a4, mode=mode, missing_cluster=0, rng=rng)
                sigma, _ = estimate_global_sigma(dd.X_list, sigma_scale=scale, rng=rng)
                yt = dd.y_global_order

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    c_ari = clustering_scores(yt, centralized_sc(dd, K4, sigma, seed=rep)["labels"])["ARI"]
                    fit = proposed_fit(dd, A, sigma, r4, use_procrustes=True)
                    Phi = fit["Phi_hat"]
                    oB = server_sc_dual(Phi, K4, seed=rep)
                    oA0 = server_sc_explicit(Phi, K4, clip_zero=False, seed=rep)
                    oA1 = server_sc_explicit(Phi, K4, clip_zero=True, seed=rep)
                    n3_ari = clustering_scores(yt, nystrom_sc(dd, K4, sigma, A, rank=r4, seed=rep)["labels"])["ARI"]

                ari_B = clustering_scores(yt, oB["labels"])["ARI"]
                ari_A0 = clustering_scores(yt, oA0["labels"])["ARI"]
                ari_A1 = clustering_scores(yt, oA1["labels"])["ARI"]
                if ari_B < 0.95:
                    fail_cnt += 1

                num_only = {
                    "ARI_cent": c_ari, "ARI_B": ari_B, "ARI_A_raw": ari_A0,
                    "ARI_A_clip": ari_A1, "ARI_nys3": n3_ari,
                    "neg_pct": 100.0 * oA0["neg_ratio"], "k_min": oA0["k_min"],
                    "d_min": oA0["d_min"], "d_min_clip": oA1["d_min"],
                    "rot_ratio": fit["health"]["rot_ratio_min"],
                    "sign_ratio": fit["health"]["sign_ratio_min"],
                }
                num_recs.append(num_only)
                diag_rows.append({"sigma_scale": scale, "anchor_mode": mode, "rep": rep, **num_only})

            g = aggregate_runs(num_recs)
            worst_k = min(x["k_min"] for x in num_recs)
            worst_d = min(x["d_min"] for x in num_recs)
            label = f"σ×{scale} {mode[:10]}"
            print(f"{label:<24}"
                  f"{format_mean_std(g['ARI_cent'],3):>14}"
                  f"{format_mean_std(g['ARI_B'],3):>14}"
                  f"{format_mean_std(g['ARI_A_raw'],3):>14}"
                  f"{format_mean_std(g['ARI_A_clip'],3):>14}"
                  f"{format_mean_std(g['ARI_nys3'],3):>14}"
                  f"{g['neg_pct'][0]:>8.1f}%"
                  f"{worst_k:>9.3f}"
                  f"{worst_d:>8.2f}"
                  f"{g['rot_ratio'][0]:>9.3f}"
                  f"{g['sign_ratio'][0]:>10.2e}"
                  f"{f'{fail_cnt}/10':>6}")

            md_lines.append(
                f"| `σ×{scale}` | `{mode}` | {format_mean_std(g['ARI_cent'],3)} | "
                f"{format_mean_std(g['ARI_B'],3)} | {format_mean_std(g['ARI_A_raw'],3)} | "
                f"{format_mean_std(g['ARI_A_clip'],3)} | {format_mean_std(g['ARI_nys3'],3)} | "
                f"{format_mean_std(g['neg_pct'],1)} | {worst_k:.3f} | {worst_d:.2f} | "
                f"{g['rot_ratio'][0]:.3f} | {g['sign_ratio'][0]:.2e} | {fail_cnt}/10 |"
            )
    md_lines.append("")
    return diag_rows


def main():
    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    md_lines = ["# 阶段 5b：难数据场景与失败边界压力测试", ""]

    run_scenario1_overlapping(summary_rows, md_lines)
    run_scenario2_manifolds(summary_rows, md_lines)
    run_scenario3_label_skew(summary_rows, md_lines)
    diag_rows = run_scenario4_boundary(md_lines)

    sum_csv = out_dir / "stage5b_summary.csv"
    with sum_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    diag_csv = out_dir / "stage5b_boundary_diag.csv"
    with diag_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(diag_rows[0].keys()))
        w.writeheader()
        w.writerows(diag_rows)

    md_path = out_dir / "stage5b_hard_scenarios.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print("\n" + "=" * 99)
    print(f"阶段 5b 全部结果已保存：\n  - {md_path}\n  - {sum_csv}\n  - {diag_csv}")
    print("=" * 99)


if __name__ == "__main__":
    main()
