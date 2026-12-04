"""
阶段 5d：大样本扩展实验 (N ∈ {2000, 5000, 10000}) —— 速度、并行墙钟时间与内存压测。

实验规格：
  - 数据分布：重叠高斯簇 K=3, d=2, cluster_std=2.5, sigma_scale=0.5, 公共锚点 a=10, 本文截断秩 r=3
  - 规模与节点组合：
      1) N = 2000,  m = 5  (每节点 n_i = 400,  n_i+a = 410  ≤ 1000 → 本地 eigh), 重复 5 次
      2) N = 5000,  m = 5  (每节点 n_i = 1000, n_i+a = 1010 > 1000 → 本地 eigsh), 重复 3 次
      3) N = 10000, m = 5  (每节点 n_i = 2000, n_i+a = 2010 > 1000 → 本地 eigsh), 重复 3 次
      4) N = 10000, m = 10 (每节点 n_i = 1000, n_i+a = 1010 > 1000 → 本地 eigsh), 重复 3 次
  - 锚点模式：random（真实随机）与 missing_cluster（强制漏簇）
  - 对比方法：
      - 集中式(上界)          : N > 2500 自动切 eigsh(k=K)
      - 本文(版本A显式,r=3)   : 本地低秩 + Procrustes + 服务器显式展开 N×N (N > 2500 用 eigsh)
      - 本文(版本B对偶,r=3)   : 本地低秩 + Procrustes + 服务器 O(N r^2) 极速对偶版（主力）
      - Nyström(l=10) / (秩3) : 共享地标法
      - DML(40:1压缩)         : 总代表点数 C = N // 40，平分到 m 台节点 (每节点 c_i = N // (40*m))
  - 防污染措施：
      - 正式计时前先跑一次小样本预热（消除 SciPy/BLAS/ARPACK 首次动态库加载延迟）；
      - 每次方法调用前执行 gc.collect()，独立开启 tracemalloc 测量峰值内存 (MB)。

运行：python -u -m experiments.stage5d_largescale
产物：
  - results/stage5d_largescale.md
  - results/stage5d_summary.csv
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import csv
import gc
from pathlib import Path
import tracemalloc
import warnings

import numpy as np

from src.data import make_gaussian_blobs, split_data, sample_anchors
from src.kernels import estimate_global_sigma
from src.metrics import (clustering_scores, kernel_block_errors,
                         aggregate_runs, format_mean_std)
from src.baselines import centralized_sc, nystrom_sc, dml_sc
from src.proposed import proposed_sc

SEED = 2026
K, d, a, r = 3, 2, 10, 3
CLUSTER_STD = 2.5
SIGMA_SCALE = 0.5

SCALE_CONFIGS = [
    (2000, 5, 5),
    (5000, 5, 3),
    (10000, 5, 3),
    (10000, 10, 3),
]


def run_with_peak_mb(fn):
    """垃圾回收后独立统计单次算法执行的 Python/NumPy 堆峰值内存 (MB = 10^6 bytes)。"""
    gc.collect()
    tracemalloc.start()
    try:
        out = fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return out, float(peak_bytes) / 1e6


def theoretical_max_matrix_mb(method_key, N, m, a, r, d, c_per_node):
    """计算单节点或服务器端单个最大核心矩阵的理论 float64 内存 (MB = 8 * 元素数 / 10^6)。"""
    n_i = N // m
    if method_key in ("centralized", "prop_A"):
        return 8.0 * (N * N) / 1e6                     # 服务器 N×N 核/拉普拉斯矩阵
    if method_key == "prop_B":
        local_k = (n_i + a) ** 2                       # 本地 (n_i+a)×(n_i+a) 核矩阵
        server_phi = N * r                             # 服务器 N×r 因子矩阵
        return 8.0 * max(local_k, server_phi) / 1e6
    if method_key == "nys_full":
        return 8.0 * max(n_i * a, N * a) / 1e6         # 服务器拼接 Phi (N, a)
    if method_key == "nys_r":
        return 8.0 * max(n_i * a, N * r) / 1e6         # 本地 C_i (n_i, a) 或服务器 Phi (N, r)
    if method_key == "dml":
        C = m * c_per_node
        return 8.0 * max(n_i * d, C * C) / 1e6         # 本地数据或服务器 C×C 核矩阵
    return np.nan


def sampled_cross_error(dd, Phi_list, sigma, max_total=1000, seed=0):
    """在每个节点均匀抽样合计约 max_total 个点估算跨节点相对重建误差，防止 O(N^2) 评测爆内存。"""
    rng = np.random.default_rng(seed)
    m = dd.m
    per = max(10, max_total // m)
    sub_X, sub_Phi = [], []
    for Xi, Pi in zip(dd.X_list, Phi_list):
        if len(Xi) <= per:
            sub_X.append(Xi)
            sub_Phi.append(Pi)
        else:
            ix = rng.choice(len(Xi), size=per, replace=False)
            sub_X.append(Xi[ix])
            sub_Phi.append(Pi[ix])
    return kernel_block_errors(sub_X, sub_Phi, sigma)["cross"]


def warmup():
    """小规模预热 SciPy cdist / eigh / eigsh / KMeans，避免首个正式样本承担冷启动耗时。"""
    rng = np.random.default_rng(0)
    X, y, c = make_gaussian_blobs(300, K, d=d, cluster_std=CLUSTER_STD, rng=rng)
    Xp, yp, _ = make_gaussian_blobs(100, K, d=d, cluster_std=CLUSTER_STD, centers=c, rng=rng)
    dd = split_data(X, y, 2, rng=rng)
    A, _ = sample_anchors(Xp, yp, a, rng=rng)
    sig, _ = estimate_global_sigma(dd.X_list, sigma_scale=SIGMA_SCALE, rng=rng)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _ = centralized_sc(dd, K, sig, seed=0)
        _ = proposed_sc(dd, K, A, sig, r=r, version="B", dense_threshold=100, seed=0)
        _ = proposed_sc(dd, K, A, sig, r=r, version="A", dense_threshold=100, seed=0)


def pack_metrics(mkey, mname, yt, dd, sigma, out, peak_mb, theo_mb, phi_list=None, is_cent=False, seed=0):
    sc = clustering_scores(yt, out["labels"])
    c = out["cost"].as_dict()
    ce = 0.0 if is_cent else (np.nan if phi_list is None else sampled_cross_error(dd, phi_list, sigma, seed=seed))
    return {
        "key": mkey,
        "method": mname,
        "ARI": sc["ARI"],
        "NMI": sc["NMI"],
        "cross_err": ce,
        "lam_max": out.get("lam_max", np.nan),
        "t_worker_ms": 1000.0 * c["time_max_worker"],
        "t_server_ms": 1000.0 * c["time_server"],
        "t_parallel_ms": 1000.0 * c["time_parallel"],
        "t_serial_ms": 1000.0 * c["time_total"],
        "peak_mb": peak_mb,
        "theo_mb": theo_mb,
        "max_node_pairs": c["max_node_pairs"],
        "comm_floats": c["comm_floats"],
    }


def fmt_err(ms):
    return "—" if np.isnan(ms[0]) else format_mean_std(ms, 3)


def main():
    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("正在执行算子冷启动预热...")
    warmup()

    print("=" * 124)
    print(f"阶段 5d 大样本扩展与内存压测：K={K}, d={d}, std={CLUSTER_STD}, σ×{SIGMA_SCALE}, a={a}, r={r}")
    print("=" * 124)

    summary_rows = []
    md_lines = [
        "# 阶段 5d：大样本扩展实验（速度、并行墙钟时间与内存开销）",
        "",
        f"- **固定参数**：重叠高斯簇 `K={K}, d={d}, cluster_std={CLUSTER_STD}, sigma_scale={SIGMA_SCALE}, a={a}, r={r}`。",
        "- **防卡死与公平设置**：本地核矩阵维数 `n_i + a > 1000` 自动走 `eigsh`；集中式与本文版本 A 在 `N > 2500` 时同样采用 `eigsh(k=K)`；跨节点误差在 1000 点均匀分层子集上估测。",
        "- **耗时与内存口径**：",
        "  - `并行墙钟(ms) = 单机最大耗时(ms) + 服务器耗时(ms)`；`串行总计(ms) = 所有节点耗时之和 + 服务器耗时`。",
        "  - `实测峰值内存(MB)` 由 `tracemalloc` 在独立 `gc.collect()` 后实测；`理论最大矩阵(MB)` 为核心单矩阵 `float64` 字节数（`8 × rows × cols / 10^6`）。",
        "",
    ]

    anchor_modes = [
        ("random", "真实随机 (random)"),
        ("missing_cluster", "强制漏簇 (missing_cluster)"),
    ]

    # 先按 (N, m, rep) 生成数据并缓存与锚点无关的集中式和 DML 结果（省去重复跑大矩阵）
    base_runs = {}
    for N, m, reps in SCALE_CONFIGS:
        dml_c = max(2, N // (40 * m))
        print(f"\n[准备基础数据与无锚基线] N={N}, m={m} (每节点 n_i={N//m}, DML 每节点 {dml_c} 点, 重复 {reps} 次)...")
        for rep in range(reps):
            rng = np.random.default_rng(SEED + rep)
            X, y, centers = make_gaussian_blobs(N, K, d=d, cluster_std=CLUSTER_STD, rng=rng)
            Xp, yp, _ = make_gaussian_blobs(600, K, d=d, cluster_std=CLUSTER_STD,
                                            centers=centers, rng=rng)
            dd = split_data(X, y, m, mode="balanced", rng=rng)
            sigma, _ = estimate_global_sigma(dd.X_list, sigma_scale=SIGMA_SCALE, rng=rng)
            yt = dd.y_global_order

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                o_cent, pk_cent = run_with_peak_mb(lambda: centralized_sc(dd, K, sigma, seed=rep))
                m_cent = pack_metrics(
                    "centralized", "集中式(上界)", yt, dd, sigma, o_cent, pk_cent,
                    theoretical_max_matrix_mb("centralized", N, m, a, r, d, dml_c),
                    is_cent=True, seed=rep,
                )
                del o_cent

                o_dml, pk_dml = run_with_peak_mb(lambda: dml_sc(dd, K, sigma, n_codewords=dml_c, seed=rep))
                m_dml = pack_metrics(
                    "dml", f"DML(总{m*dml_c}点)", yt, dd, sigma, o_dml, pk_dml,
                    theoretical_max_matrix_mb("dml", N, m, a, r, d, dml_c),
                    seed=rep,
                )
                del o_dml
                gc.collect()

            base_runs[(N, m, rep)] = (dd, Xp, yp, sigma, m_cent, m_dml)

    for anchor_mode, anchor_label in anchor_modes:
        print(f"\n{'=' * 124}\n>>> 锚点模式：{anchor_label}")
        md_lines.append(f"## 锚点模式：{anchor_label}")
        md_lines.append("")

        for N, m, reps in SCALE_CONFIGS:
            dml_c = max(2, N // (40 * m))
            n_t = (N // m) + a
            eig_branch = "eigsh" if n_t > 1000 else "eigh"
            by_m, order = {}, []

            for rep in range(reps):
                dd, Xp, yp, sigma, m_cent, m_dml = base_runs[(N, m, rep)]
                rng_a = np.random.default_rng(SEED + 20000 + rep)
                A, _ = sample_anchors(Xp, yp, a, mode=anchor_mode, missing_cluster=0, rng=rng_a)
                yt = dd.y_global_order

                items = [m_cent]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")

                    o_pA, pk_pA = run_with_peak_mb(
                        lambda: proposed_sc(dd, K, A, sigma, r=r, version="A",
                                            use_procrustes=True, seed=rep)
                    )
                    items.append(pack_metrics(
                        "prop_A", f"本文(版本A显式,r={r})", yt, dd, sigma, o_pA, pk_pA,
                        theoretical_max_matrix_mb("prop_A", N, m, a, r, d, dml_c),
                        phi_list=o_pA["aligned_X_list"], seed=rep,
                    ))
                    del o_pA

                    o_pB, pk_pB = run_with_peak_mb(
                        lambda: proposed_sc(dd, K, A, sigma, r=r, version="B",
                                            use_procrustes=True, seed=rep)
                    )
                    items.append(pack_metrics(
                        "prop_B", f"本文(版本B对偶,r={r})", yt, dd, sigma, o_pB, pk_pB,
                        theoretical_max_matrix_mb("prop_B", N, m, a, r, d, dml_c),
                        phi_list=o_pB["aligned_X_list"], seed=rep,
                    ))
                    del o_pB

                    o_nl, pk_nl = run_with_peak_mb(
                        lambda: nystrom_sc(dd, K, sigma, A, rank=None, seed=rep)
                    )
                    items.append(pack_metrics(
                        "nys_full", f"Nyström(l={a})", yt, dd, sigma, o_nl, pk_nl,
                        theoretical_max_matrix_mb("nys_full", N, m, a, r, d, dml_c),
                        phi_list=o_nl["Phi_list"], seed=rep,
                    ))
                    del o_nl

                    o_nr, pk_nr = run_with_peak_mb(
                        lambda: nystrom_sc(dd, K, sigma, A, rank=r, seed=rep)
                    )
                    items.append(pack_metrics(
                        "nys_r", f"Nyström(秩{r})", yt, dd, sigma, o_nr, pk_nr,
                        theoretical_max_matrix_mb("nys_r", N, m, a, r, d, dml_c),
                        phi_list=o_nr["Phi_list"], seed=rep,
                    ))
                    del o_nr
                    gc.collect()

                items.append(m_dml)

                for it in items:
                    mn = it["method"]
                    if mn not in by_m:
                        by_m[mn] = []
                        order.append(mn)
                    by_m[mn].append({k: v for k, v in it.items() if k not in ("key", "method")})

            sub_hdr = f"N = {N}, m = {m}（单节点 n_i={N//m}, 本地分解={eig_branch}, 重复 {reps} 次）"
            print(f"\n--- {sub_hdr} ---")
            print(f"{'方法':<21}{'ARI':>15}{'跨节点误差':>15}{'单机ms':>9}{'服务器ms':>9}{'并行ms':>9}"
                  f"{'串行ms':>9}{'实测MB':>9}{'理论矩阵MB':>11}{'单节点对数':>12}{'通信':>8}")
            print("-" * 127)

            md_lines.append(f"### `{sub_hdr}`")
            md_lines.append("")
            md_lines.append("| 方法 | ARI | NMI | 抽样跨节点误差 | 单机耗时(ms) | 服务器耗时(ms) | 并行墙钟(ms) | 串行总计(ms) | 实测峰值内存(MB) | 理论最大矩阵(MB) | 单节点峰值对数 | 通信浮点 |")
            md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

            for mn in order:
                g = aggregate_runs(by_m[mn])
                ari_s = format_mean_std(g["ARI"], 3)
                nmi_s = format_mean_std(g["NMI"], 3)
                ce_s = fmt_err(g["cross_err"])
                tw = g["t_worker_ms"][0]
                ts = g["t_server_ms"][0]
                tp = g["t_parallel_ms"][0]
                tt = g["t_serial_ms"][0]
                pk = g["peak_mb"][0]
                th = g["theo_mb"][0]
                mp = int(round(g["max_node_pairs"][0]))
                cf = int(round(g["comm_floats"][0]))

                print(f"{mn:<21}{ari_s:>15}{ce_s:>15}{tw:>9.1f}{ts:>9.1f}{tp:>9.1f}"
                      f"{tt:>9.1f}{pk:>9.2f}{th:>11.2f}{mp:>12d}{cf:>8d}")
                md_lines.append(
                    f"| {mn} | {ari_s} | {nmi_s} | {ce_s} | {tw:.1f} | {ts:.1f} | "
                    f"**{tp:.1f}** | {tt:.1f} | **{pk:.2f}** | {th:.2f} | {mp} | {cf} |"
                )
                summary_rows.append({
                    "anchor_mode": anchor_mode, "N": N, "m": m, "eig_branch": eig_branch,
                    "repeats": reps, "method": mn,
                    "ARI_mean": g["ARI"][0], "ARI_std": g["ARI"][1],
                    "NMI_mean": g["NMI"][0], "NMI_std": g["NMI"][1],
                    "cross_err_mean": g["cross_err"][0],
                    "lam_max_mean": g["lam_max"][0],
                    "t_worker_ms": tw, "t_server_ms": ts,
                    "t_parallel_ms": tp, "t_serial_ms": tt,
                    "peak_mb": pk, "theo_matrix_mb": th,
                    "max_node_pairs": mp, "comm_floats": cf,
                })
            md_lines.append("")

    sum_csv = out_dir / "stage5d_summary.csv"
    with sum_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    md_path = out_dir / "stage5d_largescale.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print("\n" + "=" * 124)
    print(f"阶段 5d 全部结果已保存：\n  - {md_path}\n  - {sum_csv}")
    print("=" * 124)


if __name__ == "__main__":
    main()
