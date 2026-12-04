"""
阶段 5e：参数敏感性实验 + 高维通信开销专项实验（全部 10 次重复）。

包含四个子实验：
  【子实验 1】公共锚点数 a 敏感性：N=900, K=3, d=2, std=2.5, m=5, r=3, σ×0.5，扫描 a ∈ {3, 4, 6, 10, 20, 40}
  【子实验 2】截断秩 r 敏感性：N=900, K=3, d=2, std=2.5, m=5, a=20, σ×0.5，扫描 r ∈ {3, 4, 5, 6, 8}，
              对比 balanced+missing_cluster 与 label_skew(α=0.3)+random，含 lam_max>1.01 越界统计
  【子实验 3】节点样本非均衡比敏感性 + 参考节点消融：N=900, K=3, m=5, a=10, r=3，扫描 ratio ∈ {1, 2, 4, 8, 16}，
              对比本文“默认选最大节点参考” vs “消融选最小节点参考”、Nyström 与 DML
  【子实验 4】高维数据通信与精度专项 (d ∈ {50, 100})：N=1000, K=3, m=5, a=10, r=3，
              采用维度归一化信噪比 box = 5.4/sqrt(d), min_dist=2.7, std=1.0, σ×0.5（集中式上界约 0.90），
              验证 d >> r 时本文通信量与维度 d 无关、显著优于集中式与 DML。

运行：python -u -m experiments.stage5e_sensitivity_and_highdim
产物：
  - results/stage5e_sensitivity_and_highdim.md
  - results/stage5e_sub1_anchors.csv
  - results/stage5e_sub2_rank.csv
  - results/stage5e_sub3_imbalance.csv
  - results/stage5e_sub4_highdim.csv
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import csv
from pathlib import Path
import warnings

import numpy as np

from src.data import make_gaussian_blobs, split_data, sample_anchors
from src.kernels import estimate_global_sigma, gaussian_kernel
from src.metrics import clustering_scores, aggregate_runs, format_mean_std
from src.baselines import centralized_sc, nystrom_sc, dml_sc
from src.proposed import proposed_sc

SEED = 2026
REPEATS = 10


def precompute_cross_ref(dd, sigma):
    Xg = dd.X_global_order
    K_true = gaussian_kernel(Xg, Xg, sigma)
    cross_mask = np.ones((len(Xg), len(Xg)), dtype=bool)
    off = 0
    for s in dd.sizes:
        cross_mask[off:off + s, off:off + s] = False
        off += s
    den = float(np.sqrt(np.sum(K_true[cross_mask] ** 2)))
    return K_true, cross_mask, den


def fast_cross_err(Phi_list, K_true, cross_mask, den):
    Phi = np.vstack(Phi_list)
    diff = K_true[cross_mask] - (Phi @ Phi.T)[cross_mask]
    return float(np.sqrt(np.sum(diff ** 2)) / den)


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# 子实验 1：公共锚点数 a 敏感性
# ---------------------------------------------------------------------------
def run_sub1_anchors(md_lines):
    N, K, d, m, r = 900, 3, 2, 5, 3
    a_list = [3, 4, 6, 10, 20, 40]
    print("=" * 112)
    print(f"【子实验 1】公共锚点数 a 敏感性 (N={N}, K={K}, m={m}, r={r}, a ∈ {a_list})")
    md_lines.extend([
        "## 子实验 1：公共锚点数 `a` 敏感性（`N=900, K=3, m=5, r=3, σ×0.5`）",
        "",
    ])

    base = {}
    for rep in range(REPEATS):
        rng = np.random.default_rng(SEED + rep)
        X, y, c = make_gaussian_blobs(N, K, d=d, cluster_std=2.5, rng=rng)
        Xp, yp, _ = make_gaussian_blobs(600, K, d=d, cluster_std=2.5, centers=c, rng=rng)
        dd = split_data(X, y, m, mode="balanced", rng=rng)
        sig, _ = estimate_global_sigma(dd.X_list, sigma_scale=0.5, rng=rng)
        Kt, cm, dc = precompute_cross_ref(dd, sig)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            c_ari = clustering_scores(dd.y_global_order, centralized_sc(dd, K, sig, seed=rep)["labels"])["ARI"]
        base[rep] = (dd, Xp, yp, sig, Kt, cm, dc, c_ari)

    cent_ms = format_mean_std(aggregate_runs([{"c": base[rep][7]} for rep in range(REPEATS)])["c"], 3)
    print(f"  (参照：集中式上界 ARI = {cent_ms})")

    csv_rows = []
    for mode in ("random", "missing_cluster"):
        print(f"\n>>> 锚点模式: {mode}")
        print(f"{'a':>4}{'本文ARI':>16}{'Nys(l=a)ARI':>16}{'Nys(秩3)ARI':>16}"
              f"{'本文跨节点误差':>16}{'Nys(秩3)误差':>16}{'本文通信':>10}{'Nys(l=a)通信':>13}{'G[-2]/G[0]':>12}")
        print("-" * 119)

        md_lines.extend([
            f"### 锚点模式：`{mode}`（集中式上界 ARI = {cent_ms}）",
            "",
            "| 锚点数 `a` | 本文(`r=3`) ARI | Nyström(`l=a`) ARI | Nyström(秩3) ARI | 本文跨节点误差 | Nyström(`l=a`) 误差 | Nyström(秩3) 误差 | 本文通信浮点 | Nyström(`l=a`) 通信 | `G[-2]/G[0]` |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])

        for a in a_list:
            recs = []
            for rep in range(REPEATS):
                dd, Xp, yp, sig, Kt, cm, dc, _ = base[rep]
                yt = dd.y_global_order
                rng_a = np.random.default_rng(SEED + 3000 + rep * 100 + a)
                A, _ = sample_anchors(Xp, yp, a, mode=mode, missing_cluster=0, rng=rng_a)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    op = proposed_sc(dd, K, A, sig, r=r, version="B", use_procrustes=True, seed=rep)
                    onl = nystrom_sc(dd, K, sig, A, rank=None, seed=rep)
                    on3 = nystrom_sc(dd, K, sig, A, rank=r, seed=rep)
                recs.append({
                    "p_ari": clustering_scores(yt, op["labels"])["ARI"],
                    "nl_ari": clustering_scores(yt, onl["labels"])["ARI"],
                    "n3_ari": clustering_scores(yt, on3["labels"])["ARI"],
                    "p_ce": fast_cross_err(op["aligned_X_list"], Kt, cm, dc),
                    "nl_ce": fast_cross_err(onl["Phi_list"], Kt, cm, dc),
                    "n3_ce": fast_cross_err(on3["Phi_list"], Kt, cm, dc),
                    "p_comm": op["cost"].comm_floats,
                    "nl_comm": onl["cost"].comm_floats,
                    "rot": op["health"]["rot_ratio_min"],
                    "sign": op["health"]["sign_ratio_min"],
                })
            g = aggregate_runs(recs)
            pc = int(round(g["p_comm"][0]))
            nlc = int(round(g["nl_comm"][0]))
            print(f"{a:>4d}{format_mean_std(g['p_ari'],3):>16}{format_mean_std(g['nl_ari'],3):>16}"
                  f"{format_mean_std(g['n3_ari'],3):>16}{format_mean_std(g['p_ce'],3):>16}"
                  f"{format_mean_std(g['n3_ce'],3):>16}{pc:>10d}{nlc:>13d}{g['rot'][0]:>12.3f}")
            md_lines.append(
                f"| `{a}` | {format_mean_std(g['p_ari'],3)} | {format_mean_std(g['nl_ari'],3)} | "
                f"{format_mean_std(g['n3_ari'],3)} | {format_mean_std(g['p_ce'],3)} | "
                f"{format_mean_std(g['nl_ce'],3)} | {format_mean_std(g['n3_ce'],3)} | "
                f"{pc} | {nlc} | {g['rot'][0]:.3f} |"
            )
            csv_rows.append({
                "anchor_mode": mode, "a": a,
                "prop_ARI_mean": g["p_ari"][0], "prop_ARI_std": g["p_ari"][1],
                "nys_l_ARI_mean": g["nl_ari"][0], "nys_l_ARI_std": g["nl_ari"][1],
                "nys_r3_ARI_mean": g["n3_ari"][0], "nys_r3_ARI_std": g["n3_ari"][1],
                "prop_cross_mean": g["p_ce"][0], "nys_l_cross_mean": g["nl_ce"][0],
                "nys_r3_cross_mean": g["n3_ce"][0],
                "prop_comm": pc, "nys_l_comm": nlc,
                "rot_ratio_mean": g["rot"][0], "sign_ratio_mean": g["sign"][0],
            })
        md_lines.append("")
    return csv_rows


# ---------------------------------------------------------------------------
# 子实验 2：截断秩 r 敏感性
# ---------------------------------------------------------------------------
def run_sub2_rank(md_lines):
    N, K, d, m, a = 900, 3, 2, 5, 20
    r_list = [3, 4, 5, 6, 8]
    print("\n" + "=" * 112)
    print(f"【子实验 2】截断秩 r 敏感性 (N={N}, K={K}, m={m}, a={a}, r ∈ {r_list})")
    md_lines.extend([
        "## 子实验 2：截断秩 `r` 敏感性（`N=900, K=3, m=5, a=20, σ×0.5`）",
        "",
    ])

    regimes = [
        ("balanced", "missing_cluster", "均衡切分 + 强制漏簇 (balanced + missing_cluster)"),
        ("label_skew", "random", "簇偏斜切分 α=0.3 + 随机锚点 (label_skew + random)"),
    ]
    csv_rows = []

    for split_mode, anchor_mode, label in regimes:
        base = {}
        for rep in range(REPEATS):
            rng = np.random.default_rng(SEED + rep)
            std_use = 2.5 if split_mode == "balanced" else 1.8
            X, y, c = make_gaussian_blobs(N, K, d=d, cluster_std=std_use, rng=rng)
            Xp, yp, _ = make_gaussian_blobs(600, K, d=d, cluster_std=std_use, centers=c, rng=rng)
            dd = split_data(X, y, m, mode=split_mode, dirichlet_alpha=0.3, min_size=20, rng=rng)
            A, _ = sample_anchors(Xp, yp, a, mode=anchor_mode, missing_cluster=0, rng=rng)
            sig, _ = estimate_global_sigma(dd.X_list, sigma_scale=0.5, rng=rng)
            Kt, cm, dc = precompute_cross_ref(dd, sig)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                c_ari = clustering_scores(dd.y_global_order, centralized_sc(dd, K, sig, seed=rep)["labels"])["ARI"]
            base[rep] = (dd, A, sig, Kt, cm, dc, c_ari)

        cent_ms = format_mean_std(aggregate_runs([{"c": base[rep][6]} for rep in range(REPEATS)])["c"], 3)
        print(f"\n>>> {label}（集中式上界 ARI = {cent_ms}）")
        print(f"{'r':>4}{'本文ARI':>16}{'同秩Nys ARI':>16}{'本文跨节点误差':>16}{'同秩Nys误差':>16}"
              f"{'lam_max>1.01':>15}{'本文通信':>10}")
        print("-" * 95)

        md_lines.extend([
            f"### {label}（集中式上界 ARI = {cent_ms}）",
            "",
            "| 截断秩 `r` | 本文(版本B) ARI | 同秩 Nyström(`秩r`) ARI | 本文跨节点误差 | 同秩 Nyström 误差 | `lam_max > 1.01` 越界次数 | 本文通信浮点 |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])

        for r in r_list:
            recs = []
            for rep in range(REPEATS):
                dd, A, sig, Kt, cm, dc, _ = base[rep]
                yt = dd.y_global_order
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    op = proposed_sc(dd, K, A, sig, r=r, version="B", use_procrustes=True, seed=rep)
                    on = nystrom_sc(dd, K, sig, A, rank=r, seed=rep)
                recs.append({
                    "p_ari": clustering_scores(yt, op["labels"])["ARI"],
                    "n_ari": clustering_scores(yt, on["labels"])["ARI"],
                    "p_ce": fast_cross_err(op["aligned_X_list"], Kt, cm, dc),
                    "n_ce": fast_cross_err(on["Phi_list"], Kt, cm, dc),
                    "pf_warn": float(op["lam_max"] > 1.01),
                    "comm": op["cost"].comm_floats,
                })
            g = aggregate_runs(recs)
            w_cnt = int(round(sum(x["pf_warn"] for x in recs)))
            cm_f = int(round(g["comm"][0]))
            print(f"{r:>4d}{format_mean_std(g['p_ari'],3):>16}{format_mean_std(g['n_ari'],3):>16}"
                  f"{format_mean_std(g['p_ce'],3):>16}{format_mean_std(g['n_ce'],3):>16}"
                  f"{f'{w_cnt}/10':>15}{cm_f:>10d}")
            md_lines.append(
                f"| `{r}` | {format_mean_std(g['p_ari'],3)} | {format_mean_std(g['n_ari'],3)} | "
                f"{format_mean_std(g['p_ce'],3)} | {format_mean_std(g['n_ce'],3)} | "
                f"{w_cnt}/10 | {cm_f} |"
            )
            csv_rows.append({
                "regime": f"{split_mode}_{anchor_mode}", "r": r,
                "prop_ARI_mean": g["p_ari"][0], "prop_ARI_std": g["p_ari"][1],
                "nys_ARI_mean": g["n_ari"][0], "nys_ARI_std": g["n_ari"][1],
                "prop_cross_mean": g["p_ce"][0], "nys_cross_mean": g["n_ce"][0],
                "pf_warn_count": w_cnt, "comm_floats": cm_f,
            })
        md_lines.append("")
    return csv_rows


# ---------------------------------------------------------------------------
# 子实验 3：节点非均衡比敏感性 + 参考节点选择消融
# ---------------------------------------------------------------------------
def run_sub3_imbalance(md_lines):
    N, K, d, m, a, r = 900, 3, 2, 5, 10, 3
    ratios = [1, 2, 4, 8, 16]
    print("\n" + "=" * 112)
    print(f"【子实验 3】节点非均衡比敏感性 + 最大/最小参考节点消融 (N={N}, m={m}, a={a}, r={r}, ratio ∈ {ratios})")
    md_lines.extend([
        "## 子实验 3：节点非均衡比敏感性与参考节点选择消融（`N=900, K=3, m=5, a=10, r=3`）",
        "",
    ])

    csv_rows = []
    for anchor_mode in ("random", "missing_cluster"):
        print(f"\n>>> 锚点模式: {anchor_mode}")
        print(f"{'比例':>5}{'最小:最大节点':>14}{'本文(最大参考)':>17}{'本文(最小参考)':>17}"
              f"{'最大参考误差':>14}{'最小参考误差':>14}{'Nys(秩3)':>15}{'DML(20点)':>15}")
        print("-" * 115)

        md_lines.extend([
            f"### 锚点模式：`{anchor_mode}`",
            "",
            "| 设定比例 | 实际 `n_min : n_max` | 本文(选最大节点参考) ARI | 本文(选最小节点参考) ARI | 最大参考跨节点误差 | 最小参考跨节点误差 | Nyström(秩3) ARI | DML(20点) ARI |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])

        for ratio in ratios:
            recs = []
            sz_pair = ""
            for rep in range(REPEATS):
                rng = np.random.default_rng(SEED + rep)
                X, y, c = make_gaussian_blobs(N, K, d=d, cluster_std=2.5, rng=rng)
                Xp, yp, _ = make_gaussian_blobs(600, K, d=d, cluster_std=2.5, centers=c, rng=rng)
                smode = "balanced" if ratio == 1 else "size_imbalanced"
                dd = split_data(X, y, m, mode=smode, imbalance_ratio=float(ratio),
                                min_size=1, rng=rng)
                if rep == 0:
                    sz_pair = f"{int(dd.sizes.min())}:{int(dd.sizes.max())}"
                rng_a = np.random.default_rng(SEED + 5000 + rep)
                A, _ = sample_anchors(Xp, yp, a, mode=anchor_mode, missing_cluster=0, rng=rng_a)
                sig, _ = estimate_global_sigma(dd.X_list, sigma_scale=0.5, rng=rng)
                Kt, cm, dc = precompute_cross_ref(dd, sig)
                yt = dd.y_global_order

                max_ref = int(np.argmax(dd.sizes))
                min_ref = int(np.argmin(dd.sizes))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    o_max = proposed_sc(dd, K, A, sig, r=r, version="B", ref_idx=max_ref, seed=rep)
                    o_min = proposed_sc(dd, K, A, sig, r=r, version="B", ref_idx=min_ref, seed=rep)
                    o_n3 = nystrom_sc(dd, K, sig, A, rank=r, seed=rep)
                    o_dml = dml_sc(dd, K, sig, n_codewords=20, seed=rep)

                recs.append({
                    "ari_max": clustering_scores(yt, o_max["labels"])["ARI"],
                    "ari_min": clustering_scores(yt, o_min["labels"])["ARI"],
                    "ce_max": fast_cross_err(o_max["aligned_X_list"], Kt, cm, dc),
                    "ce_min": fast_cross_err(o_min["aligned_X_list"], Kt, cm, dc),
                    "ari_n3": clustering_scores(yt, o_n3["labels"])["ARI"],
                    "ari_dml": clustering_scores(yt, o_dml["labels"])["ARI"],
                })

            g = aggregate_runs(recs)
            print(f"{ratio:>5d}{sz_pair:>14}{format_mean_std(g['ari_max'],3):>17}"
                  f"{format_mean_std(g['ari_min'],3):>17}{format_mean_std(g['ce_max'],3):>14}"
                  f"{format_mean_std(g['ce_min'],3):>14}{format_mean_std(g['ari_n3'],3):>15}"
                  f"{format_mean_std(g['ari_dml'],3):>15}")
            md_lines.append(
                f"| `1:{ratio}` | `{sz_pair}` | **{format_mean_std(g['ari_max'],3)}** | "
                f"{format_mean_std(g['ari_min'],3)} | {format_mean_std(g['ce_max'],3)} | "
                f"{format_mean_std(g['ce_min'],3)} | {format_mean_std(g['ari_n3'],3)} | "
                f"{format_mean_std(g['ari_dml'],3)} |"
            )
            csv_rows.append({
                "anchor_mode": anchor_mode, "ratio": ratio, "min_max_sizes": sz_pair,
                "prop_maxref_ARI_mean": g["ari_max"][0], "prop_maxref_ARI_std": g["ari_max"][1],
                "prop_minref_ARI_mean": g["ari_min"][0], "prop_minref_ARI_std": g["ari_min"][1],
                "prop_maxref_cross_mean": g["ce_max"][0], "prop_minref_cross_mean": g["ce_min"][0],
                "nys_r3_ARI_mean": g["ari_n3"][0], "dml_ARI_mean": g["ari_dml"][0],
            })
        md_lines.append("")
    return csv_rows


# ---------------------------------------------------------------------------
# 子实验 4：高维数据通信与精度专项 (d = 50, 100)
# ---------------------------------------------------------------------------
def run_sub4_highdim(md_lines):
    N, K, m, a, r = 1000, 3, 5, 10, 3
    d_list = [50, 100]
    print("\n" + "=" * 112)
    print(f"【子实验 4】高维数据通信与精度专项 (N={N}, K={K}, m={m}, a={a}, r={r}, d ∈ {d_list})")
    md_lines.extend([
        "## 子实验 4：高维数据通信开销与精度专项（`d ∈ {50, 100}`, `N=1000, K=3, m=5, a=10, r=3`）",
        "- **防维数灾难标定**：簇中心采样盒设为 `box = 5.4 / sqrt(d)`、最小中心距 `min_dist = 2.7`、簇内各向同性噪声 `std = 1.0`、`sigma_scale = 0.5`，保持本质信噪比与维度无关，使集中式上界稳定落在 `~0.90`。",
        "",
    ])

    csv_rows = []
    for d in d_list:
        box = 5.4 / np.sqrt(d)
        for anchor_mode in ("random", "missing_cluster"):
            by_m, order = {}, []
            for rep in range(REPEATS):
                rng = np.random.default_rng(SEED + rep)
                X, y, c = make_gaussian_blobs(N, K, d=d, cluster_std=1.0,
                                              box=box, min_dist=2.7, rng=rng)
                Xp, yp, _ = make_gaussian_blobs(500, K, d=d, cluster_std=1.0,
                                                centers=c, rng=rng)
                dd = split_data(X, y, m, mode="balanced", rng=rng)
                rng_a = np.random.default_rng(SEED + 7000 + rep)
                A, _ = sample_anchors(Xp, yp, a, mode=anchor_mode, missing_cluster=0, rng=rng_a)
                sig, _ = estimate_global_sigma(dd.X_list, sigma_scale=0.5, rng=rng)
                Kt, cm, dc = precompute_cross_ref(dd, sig)
                yt = dd.y_global_order

                def add_it(name, labels, phi_list, cost_obj):
                    sc = clustering_scores(yt, labels)
                    ce = (0.0 if name == "集中式(上界)"
                          else (np.nan if phi_list is None else fast_cross_err(phi_list, Kt, cm, dc)))
                    if name not in by_m:
                        by_m[name] = []
                        order.append(name)
                    by_m[name].append({
                        "ARI": sc["ARI"], "NMI": sc["NMI"], "cross_err": ce,
                        "comm": cost_obj.comm_floats, "pairs": cost_obj.max_node_pairs,
                    })

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    oc = centralized_sc(dd, K, sig, seed=rep)
                    add_it("集中式(上界)", oc["labels"], None, oc["cost"])

                    op = proposed_sc(dd, K, A, sig, r=r, version="B", use_procrustes=True, seed=rep)
                    add_it(f"本文(版本B,r={r})", op["labels"], op["aligned_X_list"], op["cost"])

                    onl = nystrom_sc(dd, K, sig, A, rank=None, seed=rep)
                    add_it(f"Nyström(l={a})", onl["labels"], onl["Phi_list"], onl["cost"])

                    onr = nystrom_sc(dd, K, sig, A, rank=r, seed=rep)
                    add_it(f"Nyström(秩{r})", onr["labels"], onr["Phi_list"], onr["cost"])

                    od = dml_sc(dd, K, sig, n_codewords=20, seed=rep)
                    add_it("DML(总100点)", od["labels"], None, od["cost"])

            cent_comm = aggregate_runs(by_m["集中式(上界)"])["comm"][0]
            print(f"\n>>> 特征维数 d = {d}, 锚点模式: {anchor_mode}")
            print(f"{'方法':<20}{'ARI':>16}{'NMI':>16}{'跨节点误差':>16}{'通信浮点数':>12}{'相对集中式通信比':>16}")
            print("-" * 98)

            md_lines.extend([
                f"### 维数 `d = {d}` — 锚点模式：`{anchor_mode}`",
                "",
                "| 方法 | ARI | NMI | 跨节点核重建误差 | 通信浮点数 | 相对集中式通信占比 |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ])

            for mn in order:
                g = aggregate_runs(by_m[mn])
                ce_s = "—" if np.isnan(g["cross_err"][0]) else format_mean_std(g["cross_err"], 3)
                cf = int(round(g["comm"][0]))
                pct = 100.0 * cf / cent_comm
                print(f"{mn:<20}{format_mean_std(g['ARI'],3):>16}{format_mean_std(g['NMI'],3):>16}"
                      f"{ce_s:>16}{cf:>12d}{f'{pct:.1f}%':>16}")
                md_lines.append(
                    f"| {mn} | {format_mean_std(g['ARI'],3)} | {format_mean_std(g['NMI'],3)} | "
                    f"{ce_s} | **{cf}** | {pct:.1f}% |"
                )
                csv_rows.append({
                    "d": d, "anchor_mode": anchor_mode, "method": mn,
                    "ARI_mean": g["ARI"][0], "ARI_std": g["ARI"][1],
                    "NMI_mean": g["NMI"][0], "NMI_std": g["NMI"][1],
                    "cross_err_mean": g["cross_err"][0],
                    "comm_floats": cf, "comm_pct_vs_centralized": pct,
                })
            md_lines.append("")
    return csv_rows


def main():
    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    md_lines = ["# 阶段 5e：参数敏感性实验与高维通信开销专项实验", ""]

    r1 = run_sub1_anchors(md_lines)
    r2 = run_sub2_rank(md_lines)
    r3 = run_sub3_imbalance(md_lines)
    r4 = run_sub4_highdim(md_lines)

    save_csv(out_dir / "stage5e_sub1_anchors.csv", r1)
    save_csv(out_dir / "stage5e_sub2_rank.csv", r2)
    save_csv(out_dir / "stage5e_sub3_imbalance.csv", r3)
    save_csv(out_dir / "stage5e_sub4_highdim.csv", r4)

    md_path = out_dir / "stage5e_sensitivity_and_highdim.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print("\n" + "=" * 112)
    print(f"阶段 5e 全部结果已保存：\n  - {md_path}\n  - {out_dir / 'stage5e_sub1_anchors.csv'}"
          f"\n  - {out_dir / 'stage5e_sub2_rank.csv'}\n  - {out_dir / 'stage5e_sub3_imbalance.csv'}"
          f"\n  - {out_dir / 'stage5e_sub4_highdim.csv'}")
    print("=" * 112)


if __name__ == "__main__":
    main()
