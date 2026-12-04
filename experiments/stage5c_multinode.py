"""
阶段 5c：多节点扩展实验 (m ∈ {2, 5, 10})。

实验设计：
  - 数据集：重叠高斯簇 N=900, K=3, d=2, cluster_std=2.5, sigma_scale=0.5, 锚点数 a=10, 重复 10 次
  - 节点规模：m ∈ {2, 5, 10}
  - 切分模式：balanced（均衡切分） vs size_imbalanced（1:...:4 样本量不均）
  - 锚点模式：random（真实随机） vs missing_cluster（强制漏簇）
  - 对比方法：
      集中式(上界)、Nyström(l=10)、Nyström(秩3)、Nyström(秩5)、DML(每节点20点)、
      本文(有对齐,r=3)、本文(有对齐,r=5)、本文(无对齐,r=3)
  - 额外专项核验：
      1) 版本 B 新增的 O(1) 预警指标 lam_max 与跨 (m-1) 台非参考节点的对齐健康指标 G[-2]/G[0]、G[-1]/G[0]；
      2) 在 size_imbalanced 下对比“选最大节点作参考 (argmax n_i)”与“选最小节点作参考 (argmin n_i)”的稳健性差异。

运行：python -u -m experiments.stage5c_multinode
产物：
  - results/stage5c_multinode.md
  - results/stage5c_summary.csv
  - results/stage5c_health_and_ref.csv
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import csv
from pathlib import Path
import warnings

import numpy as np

from src.data import make_gaussian_blobs, split_data, sample_anchors
from src.kernels import estimate_global_sigma, gaussian_kernel
from src.metrics import (clustering_scores, kernel_block_errors,
                         aggregate_runs, format_mean_std)
from src.baselines import centralized_sc, nystrom_sc, dml_sc
from src.proposed import proposed_sc

SEED = 2026
N, K, d, a = 900, 3, 2, 10
CLUSTER_STD = 2.5
SIGMA_SCALE = 0.5
DML_CODEWORDS = 20
M_LIST = [2, 5, 10]
REPEATS = 10


def precompute_cross_ref(dd, sigma):
    """预计算真实全局核矩阵与跨节点掩码（N=900 仅 6.5MB，避免同一份数据重复算 6 次真实核）。"""
    Xg = dd.X_global_order
    K_true = gaussian_kernel(Xg, Xg, sigma)
    cross_mask = np.ones((len(Xg), len(Xg)), dtype=bool)
    offset = 0
    for s in dd.sizes:
        cross_mask[offset:offset + s, offset:offset + s] = False
        offset += s
    den_cross = float(np.sqrt(np.sum(K_true[cross_mask] ** 2)))
    return K_true, cross_mask, den_cross


def fast_cross_err(Phi_list, K_true, cross_mask, den_cross):
    Phi = np.vstack(Phi_list)
    K_hat = Phi @ Phi.T
    diff = K_true[cross_mask] - K_hat[cross_mask]
    return float(np.sqrt(np.sum(diff ** 2)) / den_cross)


def fmt_err(ms):
    return "—" if np.isnan(ms[0]) else format_mean_std(ms, 3)


def main():
    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 先用 1 个样本快速校验 fast_cross_err 与 kernel_block_errors 精度严格一致
    rng0 = np.random.default_rng(SEED)
    X0, y0, _ = make_gaussian_blobs(90, 3, d=2, cluster_std=2.5, rng=rng0)
    dd0 = split_data(X0, y0, 3, rng=rng0)
    sig0, _ = estimate_global_sigma(dd0.X_list, sigma_scale=0.5, rng=rng0)
    P0 = [rng0.standard_normal((s, 3)) for s in dd0.sizes]
    Kt0, cm0, dc0 = precompute_cross_ref(dd0, sig0)
    assert np.isclose(fast_cross_err(P0, Kt0, cm0, dc0),
                      kernel_block_errors(dd0.X_list, P0, sig0)["cross"], atol=1e-14)

    print("=" * 108)
    print(f"阶段 5c 多节点扩展实验：N={N}, K={K}, d={d}, std={CLUSTER_STD}, σ×{SIGMA_SCALE}, a={a}, m∈{M_LIST}, 重复 {REPEATS} 次")
    print("=" * 108)

    summary_rows = []
    diag_rows = []
    md_lines = [
        "# 阶段 5c：多节点扩展实验（`m ∈ {2, 5, 10}`）",
        "",
        f"- **固定参数**：重叠高斯簇 `N={N}, K={K}, d={d}, cluster_std={CLUSTER_STD}, sigma_scale={SIGMA_SCALE}, a={a}`，重复 `{REPEATS}` 次。",
        "- **记账说明**：`单节点峰值对数` 表示单个节点（或服务器）单次核矩阵计算的最大元素数（决定并行墙钟瓶颈）；`总相似度对数` 表示全系统所有节点核计算元素数之和。",
        "",
    ]

    split_configs = [
        ("balanced", "均衡切分 (balanced)"),
        ("size_imbalanced", "样本量不均 (size_imbalanced, 1:...:4)"),
    ]
    anchor_configs = [
        ("random", "真实随机 (random)"),
        ("missing_cluster", "强制漏簇 (missing_cluster)"),
    ]

    # 缓存基础数据与集中式上界（与 anchor_mode 无关）
    base_cache = {}
    for split_mode, _ in split_configs:
        for m in M_LIST:
            for rep in range(REPEATS):
                rng = np.random.default_rng(SEED + rep)
                X, y, centers = make_gaussian_blobs(N, K, d=d, cluster_std=CLUSTER_STD, rng=rng)
                Xp, yp, _ = make_gaussian_blobs(500, K, d=d, cluster_std=CLUSTER_STD,
                                                centers=centers, rng=rng)
                dd = split_data(X, y, m, mode=split_mode, imbalance_ratio=4.0,
                                min_size=25, rng=rng)
                sigma, _ = estimate_global_sigma(dd.X_list, sigma_scale=SIGMA_SCALE, rng=rng)
                Kt, cm, dc = precompute_cross_ref(dd, sigma)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    cent_out = centralized_sc(dd, K, sigma, seed=rep)
                    dml_out = dml_sc(dd, K, sigma, n_codewords=DML_CODEWORDS, seed=rep)
                base_cache[(split_mode, m, rep)] = (dd, Xp, yp, sigma, Kt, cm, dc, cent_out, dml_out)

    for split_mode, split_label in split_configs:
        for anchor_mode, anchor_label in anchor_configs:
            sec_title = f"{split_label} | 锚点: {anchor_label}"
            print(f"\n{'=' * 108}\n>>> 组合场景：{sec_title}")
            md_lines.append(f"## {sec_title}")
            md_lines.append("")

            for m in M_LIST:
                by_m, order = {}, []
                sizes_example = None

                for rep in range(REPEATS):
                    dd, Xp, yp, sigma, Kt, cm, dc, cent_out, dml_out = base_cache[(split_mode, m, rep)]
                    if rep == 0:
                        sizes_example = dd.sizes.tolist()
                    # 独立派生锚点种子，保证同一 rep、不同 m 使用完全相同的公共锚点集 A！
                    rng_a = np.random.default_rng(SEED + 10000 + rep)
                    A, _ = sample_anchors(Xp, yp, a, mode=anchor_mode,
                                          missing_cluster=0, rng=rng_a)
                    yt = dd.y_global_order

                    def rec_add(name, labels, phi_list, cost_obj):
                        sc = clustering_scores(yt, labels)
                        ce = (0.0 if name == "集中式(上界)"
                              else (np.nan if phi_list is None
                                    else fast_cross_err(phi_list, Kt, cm, dc)))
                        c = cost_obj.as_dict()
                        if name not in by_m:
                            by_m[name] = []
                            order.append(name)
                        by_m[name].append({
                            "ARI": sc["ARI"], "NMI": sc["NMI"], "cross_err": ce,
                            "max_node_pairs": c["max_node_pairs"],
                            "kernel_pairs": c["kernel_pairs"],
                            "comm_floats": c["comm_floats"],
                        })

                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        rec_add("集中式(上界)", cent_out["labels"], None, cent_out["cost"])

                        o_nl = nystrom_sc(dd, K, sigma, A, rank=None, seed=rep)
                        rec_add(f"Nyström(l={a})", o_nl["labels"], o_nl["Phi_list"], o_nl["cost"])

                        o_n3 = nystrom_sc(dd, K, sigma, A, rank=3, seed=rep)
                        rec_add("Nyström(秩3)", o_n3["labels"], o_n3["Phi_list"], o_n3["cost"])

                        o_n5 = nystrom_sc(dd, K, sigma, A, rank=5, seed=rep)
                        rec_add("Nyström(秩5)", o_n5["labels"], o_n5["Phi_list"], o_n5["cost"])

                        rec_add(f"DML(每节点{DML_CODEWORDS}点)", dml_out["labels"], None, dml_out["cost"])

                        o_p3 = proposed_sc(dd, K, A, sigma, r=3, version="B",
                                           use_procrustes=True, seed=rep)
                        rec_add("本文(有对齐,r=3)", o_p3["labels"], o_p3["aligned_X_list"], o_p3["cost"])

                        o_p5 = proposed_sc(dd, K, A, sigma, r=5, version="B",
                                           use_procrustes=True, seed=rep)
                        rec_add("本文(有对齐,r=5)", o_p5["labels"], o_p5["aligned_X_list"], o_p5["cost"])

                        o_u3 = proposed_sc(dd, K, A, sigma, r=3, version="B",
                                           use_procrustes=False, seed=rep)
                        rec_add("本文(无对齐,r=3)", o_u3["labels"], o_u3["aligned_X_list"], o_u3["cost"])

                        # 额外记录健康指标与“选最小节点当参考”对比
                        min_ref = int(np.argmin(dd.sizes))
                        o_minref = proposed_sc(dd, K, A, sigma, r=3, version="B",
                                               use_procrustes=True, ref_idx=min_ref, seed=rep)
                        diag_rows.append({
                            "split_mode": split_mode, "anchor_mode": anchor_mode,
                            "m": m, "rep": rep,
                            "ARI_r3_maxref": clustering_scores(yt, o_p3["labels"])["ARI"],
                            "ARI_r3_minref": clustering_scores(yt, o_minref["labels"])["ARI"],
                            "cross_r3_maxref": fast_cross_err(o_p3["aligned_X_list"], Kt, cm, dc),
                            "cross_r3_minref": fast_cross_err(o_minref["aligned_X_list"], Kt, cm, dc),
                            "lam_max_r3": o_p3["lam_max"],
                            "lam_max_r5": o_p5["lam_max"],
                            "pf_warn_r3": float(o_p3["lam_max"] > 1.01),
                            "pf_warn_r5": float(o_p5["lam_max"] > 1.01),
                            "rot_ratio_r3": o_p3["health"]["rot_ratio_min"],
                            "sign_ratio_r3": o_p3["health"]["sign_ratio_min"],
                        })

                sub = f"m = {m}（rep0 节点样本数: {sizes_example}）"
                print(f"\n--- {sub} ---")
                print(f"{'方法':<22}{'ARI':>16}{'NMI':>16}{'跨节点误差':>16}{'单节点峰值对数':>15}{'总相似度对数':>13}{'通信浮点':>10}")
                print("-" * 108)

                md_lines.append(f"### `m = {m}`（示例节点样本分布：`{sizes_example}`）")
                md_lines.append("")
                md_lines.append("| 方法 | ARI | NMI | 跨节点核重建误差 | 单节点峰值对数 | 总相似度对数 | 通信浮点数 |")
                md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

                for mn in order:
                    g = aggregate_runs(by_m[mn])
                    ari_s = format_mean_std(g["ARI"], 3)
                    nmi_s = format_mean_std(g["NMI"], 3)
                    ce_s = fmt_err(g["cross_err"])
                    mp = int(round(g["max_node_pairs"][0]))
                    tp = int(round(g["kernel_pairs"][0]))
                    cf = int(round(g["comm_floats"][0]))
                    print(f"{mn:<22}{ari_s:>16}{nmi_s:>16}{ce_s:>16}{mp:>15d}{tp:>13d}{cf:>10d}")
                    md_lines.append(f"| {mn} | {ari_s} | {nmi_s} | {ce_s} | {mp} | {tp} | {cf} |")
                    summary_rows.append({
                        "split_mode": split_mode, "anchor_mode": anchor_mode, "m": m, "method": mn,
                        "ARI_mean": g["ARI"][0], "ARI_std": g["ARI"][1],
                        "NMI_mean": g["NMI"][0], "NMI_std": g["NMI"][1],
                        "cross_err_mean": g["cross_err"][0], "cross_err_std": g["cross_err"][1],
                        "max_node_pairs": mp, "total_kernel_pairs": tp, "comm_floats": cf,
                    })
                md_lines.append("")

    # 汇总表 2：版本 B 健康指标 + 最大参考节点 vs 最小参考节点稳健性
    print("\n" + "=" * 108)
    print("【专项汇总】版本 B 可靠性预警 lam_max>1.01、对齐奇异值比值、以及参考节点选择对比")
    hdr2 = (f"{'切分':<16}{'锚点':<16}{'m':>3}{'最大参考ARI':>16}{'最小参考ARI':>16}"
            f"{'越界(r=3)':>10}{'越界(r=5)':>10}{'G[-2]/G[0]':>12}{'G[-1]/G[0]':>12}")
    print(hdr2)
    print("-" * len(hdr2))

    md_lines.extend([
        "## 专项诊断：版本 B `lam_max > 1.01` 越界预警与参考节点选择稳健性",
        "",
        "| 切分模式 | 锚点模式 | `m` | 选最大节点参考 ARI (`r=3`) | 选最小节点参考 ARI (`r=3`) | `lam_max>1.01` 次数 (`r=3`) | `lam_max>1.01` 次数 (`r=5`) | 最低均值 `G[-2]/G[0]` | 最低均值 `G[-1]/G[0]` |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for split_mode, _ in split_configs:
        for anchor_mode, _ in anchor_configs:
            for m in M_LIST:
                sub_recs = [
                    {k: v for k, v in r.items() if k not in ("split_mode", "anchor_mode")}
                    for r in diag_rows
                    if r["split_mode"] == split_mode and r["anchor_mode"] == anchor_mode and r["m"] == m
                ]
                g = aggregate_runs(sub_recs)
                w3 = int(round(sum(x["pf_warn_r3"] for x in sub_recs)))
                w5 = int(round(sum(x["pf_warn_r5"] for x in sub_recs)))
                print(f"{split_mode:<16}{anchor_mode:<16}{m:>3d}"
                      f"{format_mean_std(g['ARI_r3_maxref'],3):>16}"
                      f"{format_mean_std(g['ARI_r3_minref'],3):>16}"
                      f"{f'{w3}/10':>10}"
                      f"{f'{w5}/10':>10}"
                      f"{g['rot_ratio_r3'][0]:>12.3f}"
                      f"{g['sign_ratio_r3'][0]:>12.2e}")
                md_lines.append(
                    f"| `{split_mode}` | `{anchor_mode}` | {m} | "
                    f"{format_mean_std(g['ARI_r3_maxref'],3)} | {format_mean_std(g['ARI_r3_minref'],3)} | "
                    f"{w3}/10 | {w5}/10 | "
                    f"{g['rot_ratio_r3'][0]:.3f} | {g['sign_ratio_r3'][0]:.2e} |"
                )
    md_lines.append("")

    sum_csv = out_dir / "stage5c_summary.csv"
    with sum_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    diag_csv = out_dir / "stage5c_health_and_ref.csv"
    with diag_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(diag_rows[0].keys()))
        w.writeheader()
        w.writerows(diag_rows)

    md_path = out_dir / "stage5c_multinode.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print("\n" + "=" * 108)
    print(f"阶段 5c 全部结果已保存：\n  - {md_path}\n  - {sum_csv}\n  - {diag_csv}")
    print("=" * 108)


if __name__ == "__main__":
    main()
