"""
阶段 5a：复现小规模标杆实验，输出正式对比表并落盘到 results/ 目录。

实验配置：
  - 数据规模：N=180, K=3, d=2, m=2（均衡切分，每台 n_i=90）, a=6, r=3, 重复 10 次
  - 锚点模式：stratified（分层全覆盖）/ random（真实随机）/ missing_cluster（强制漏掉簇 0）
  - 核宽缩放：sigma_scale ∈ {1.0, 0.5}
  - 对比方法：
      1) 集中式（上界）
      2) Nyström (l=6)
      3) Nyström (秩3)
      4) DML (每节点 20 代表点)
      5) 本文方法（有对齐，版本 B）
      6) 本文方法（无对齐消融，版本 B）

运行：python -m experiments.stage5a_benchmark
产物：
  - results/stage5a_summary.csv   （均值与标准差汇总表，便于制图与转 LaTeX）
  - results/stage5a_raw.csv       （360 次单次实验全量明细，便于核查极端值）
  - results/stage5a_benchmark.md  （可直接粘贴进论文草稿的 Markdown 正式对比表）
"""
import csv
from pathlib import Path
import warnings

import numpy as np

from src.data import make_gaussian_blobs, split_data, sample_anchors
from src.kernels import estimate_global_sigma
from src.metrics import (clustering_scores, kernel_block_errors,
                         aggregate_runs, format_mean_std)
from src.baselines import centralized_sc, nystrom_sc, dml_sc
from src.proposed import proposed_sc

SEED = 2026
N, K, d, m, a, r = 180, 3, 2, 2, 6, 3
DML_CODEWORDS = 20
REPEATS = 10

ANCHOR_MODES = [
    ("stratified", "分层全覆盖 (stratified)"),
    ("random", "真实随机 (random)"),
    ("missing_cluster", "强制漏簇 (missing_cluster)"),
]
SIGMA_SCALES = [1.0, 0.5]


def make_case(rep, anchor_mode, sigma_scale):
    """固定随机种子生成第 rep 次的数据、切分、公共池锚点与全局核宽。"""
    rng = np.random.default_rng(SEED + rep)
    X, y, centers = make_gaussian_blobs(N, K, d=d, cluster_std=1.0, rng=rng)
    Xp, yp, _ = make_gaussian_blobs(300, K, d=d, cluster_std=1.0,
                                    centers=centers, rng=rng)
    dd = split_data(X, y, m, mode="balanced", rng=rng)
    A, yA = sample_anchors(Xp, yp, a, mode=anchor_mode,
                           missing_cluster=0, rng=rng)
    sigma, _ = estimate_global_sigma(dd.X_list, sigma_scale=sigma_scale, rng=rng)
    return dd, A, yA, sigma


def evaluate_one_case(dd, A, sigma, rep):
    """在同一份数据与锚点上运行全部 6 种方法，统一记账口径。"""
    yt = dd.y_global_order
    results = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # 1. 集中式（上界）
        out = centralized_sc(dd, K, sigma, seed=rep)
        sc = clustering_scores(yt, out["labels"])
        c = out["cost"].as_dict()
        results.append({
            "method": "集中式(上界)",
            "ARI": sc["ARI"], "NMI": sc["NMI"],
            "cross_err": 0.0, "within_err": 0.0,
            "kernel_pairs": c["kernel_pairs"], "comm_floats": c["comm_floats"],
            "time_ms": 1000.0 * c["time_total"],
        })

        # 2. Nyström (l=6)
        out = nystrom_sc(dd, K, sigma, landmarks=A, rank=None, seed=rep)
        sc = clustering_scores(yt, out["labels"])
        eb = kernel_block_errors(dd.X_list, out["Phi_list"], sigma)
        c = out["cost"].as_dict()
        results.append({
            "method": f"Nyström(l={a})",
            "ARI": sc["ARI"], "NMI": sc["NMI"],
            "cross_err": eb["cross"], "within_err": eb["within"],
            "kernel_pairs": c["kernel_pairs"], "comm_floats": c["comm_floats"],
            "time_ms": 1000.0 * c["time_total"],
        })

        # 3. Nyström (秩3)
        out = nystrom_sc(dd, K, sigma, landmarks=A, rank=r, seed=rep)
        sc = clustering_scores(yt, out["labels"])
        eb = kernel_block_errors(dd.X_list, out["Phi_list"], sigma)
        c = out["cost"].as_dict()
        results.append({
            "method": f"Nyström(秩{r})",
            "ARI": sc["ARI"], "NMI": sc["NMI"],
            "cross_err": eb["cross"], "within_err": eb["within"],
            "kernel_pairs": c["kernel_pairs"], "comm_floats": c["comm_floats"],
            "time_ms": 1000.0 * c["time_total"],
        })

        # 4. DML 代表点法
        out = dml_sc(dd, K, sigma, n_codewords=DML_CODEWORDS, seed=rep)
        sc = clustering_scores(yt, out["labels"])
        c = out["cost"].as_dict()
        results.append({
            "method": f"DML(每节点{DML_CODEWORDS}点)",
            "ARI": sc["ARI"], "NMI": sc["NMI"],
            "cross_err": np.nan, "within_err": np.nan,
            "kernel_pairs": c["kernel_pairs"], "comm_floats": c["comm_floats"],
            "time_ms": 1000.0 * c["time_total"],
        })

        # 5. 本文方法（有对齐，版本 B）
        out = proposed_sc(dd, K, A, sigma, r, version="B",
                          use_procrustes=True, seed=rep)
        sc = clustering_scores(yt, out["labels"])
        eb = kernel_block_errors(dd.X_list, out["aligned_X_list"], sigma)
        c = out["cost"].as_dict()
        results.append({
            "method": f"本文(有对齐,版本B,r={r})",
            "ARI": sc["ARI"], "NMI": sc["NMI"],
            "cross_err": eb["cross"], "within_err": eb["within"],
            "kernel_pairs": c["kernel_pairs"], "comm_floats": c["comm_floats"],
            "time_ms": 1000.0 * c["time_total"],
        })

        # 6. 本文方法（无对齐消融，版本 B）
        out = proposed_sc(dd, K, A, sigma, r, version="B",
                          use_procrustes=False, seed=rep)
        sc = clustering_scores(yt, out["labels"])
        eb = kernel_block_errors(dd.X_list, out["aligned_X_list"], sigma)
        c = out["cost"].as_dict()
        results.append({
            "method": f"本文(无对齐消融,r={r})",
            "ARI": sc["ARI"], "NMI": sc["NMI"],
            "cross_err": eb["cross"], "within_err": eb["within"],
            "kernel_pairs": c["kernel_pairs"], "comm_floats": c["comm_floats"],
            "time_ms": 1000.0 * c["time_total"],
        })

    return results


def fmt_err(ms):
    if np.isnan(ms[0]):
        return "—"
    return format_mean_std(ms, 3)


def main():
    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = []
    summary_rows = []
    md_lines = [
        "# 阶段 5a：小规模标杆实验正式对比表",
        "",
        f"- **固定参数**：`N={N}, K={K}, d={d}, m={m}`（均衡切分 `n_i=90`），公共锚点数 `a={a}`，截断秩 `r={r}`，独立重复 `{REPEATS}` 次（`SEED={SEED}..{SEED + REPEATS - 1}`）。",
        "- **记账口径**：",
        "  - `相似度计算对数`：全流程调用核函数的矩阵元素总数（不利用对称性折半，各方法统一口径）。",
        f"  - `通信浮点数`：节点与服务器在 1 轮通信中传输的浮点数总数（集中式上传原始坐标 `N*d={N*d}`；Nyström 上传 `N*k` 并下发投影矩阵 `m*l*k`；DML 上传代表点 `C*d` 并下发代表点标签 `C`；本文上传 `sum_i (n_i+a)*r = {(90+a)*2*r}`）。",
        "  - DML 直接对代表点建图聚类，不构造全局样本级核近似，故跨节点核重建误差记为 `—`。",
        "",
    ]

    print("=" * 94)
    print(f"阶段 5a 标杆实验：N={N}, K={K}, d={d}, m={m}, a={a}, r={r}, 重复 {REPEATS} 次")
    print("=" * 94)

    for scale in SIGMA_SCALES:
        for mode_key, mode_label in ANCHOR_MODES:
            by_method = {}
            method_order = []
            sigmas = []
            missing_counts = 0

            for rep in range(REPEATS):
                dd, A, yA, sigma = make_case(rep, mode_key, scale)
                sigmas.append(sigma)
                if (np.bincount(yA, minlength=K) == 0).any():
                    missing_counts += 1

                res_list = evaluate_one_case(dd, A, sigma, rep)
                for item in res_list:
                    mname = item["method"]
                    if mname not in by_method:
                        by_method[mname] = []
                        method_order.append(mname)
                    rec = {k: v for k, v in item.items() if k != "method"}
                    by_method[mname].append(rec)
                    raw_rows.append({
                        "sigma_scale": scale,
                        "anchor_mode": mode_key,
                        "rep": rep,
                        "sigma": round(sigma, 6),
                        "method": mname,
                        **rec,
                    })

            mean_sig = float(np.mean(sigmas))
            title = (f"核宽缩放 σ×{scale} (均值 σ={mean_sig:.3f}) | "
                     f"锚点模式: {mode_label} | 实际缺簇次数: {missing_counts}/{REPEATS}")
            print(f"\n>>> {title}")
            print(f"{'方法':<22}{'ARI':>17}{'NMI':>17}{'跨节点误差':>17}{'相似度对数':>12}{'通信浮点':>10}")
            print("-" * 94)

            md_lines.append(f"## σ×{scale} — {mode_label}（均值 σ={mean_sig:.3f}，实际缺簇 {missing_counts}/{REPEATS} 次）")
            md_lines.append("")
            md_lines.append("| 方法 | ARI | NMI | 跨节点核重建误差 | 相似度计算对数 | 通信浮点数 |")
            md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")

            for mname in method_order:
                g = aggregate_runs(by_method[mname])
                ari_s = format_mean_std(g["ARI"], 3)
                nmi_s = format_mean_std(g["NMI"], 3)
                cerr_s = fmt_err(g["cross_err"])
                kp = int(round(g["kernel_pairs"][0]))
                cf = int(round(g["comm_floats"][0]))

                print(f"{mname:<22}{ari_s:>17}{nmi_s:>17}{cerr_s:>17}{kp:>12d}{cf:>10d}")
                md_lines.append(f"| {mname} | {ari_s} | {nmi_s} | {cerr_s} | {kp} | {cf} |")

                summary_rows.append({
                    "sigma_scale": scale,
                    "anchor_mode": mode_key,
                    "missing_runs": missing_counts,
                    "method": mname,
                    "ARI_mean": g["ARI"][0], "ARI_std": g["ARI"][1],
                    "NMI_mean": g["NMI"][0], "NMI_std": g["NMI"][1],
                    "cross_err_mean": g["cross_err"][0], "cross_err_std": g["cross_err"][1],
                    "within_err_mean": g["within_err"][0], "within_err_std": g["within_err"][1],
                    "kernel_pairs": kp,
                    "comm_floats": cf,
                    "time_ms_mean": g["time_ms"][0],
                })
            md_lines.append("")

    # 写入 CSV 与 Markdown
    raw_csv = out_dir / "stage5a_raw.csv"
    with raw_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    sum_csv = out_dir / "stage5a_summary.csv"
    with sum_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    md_path = out_dir / "stage5a_benchmark.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print("\n" + "=" * 94)
    print(f"结果已保存：\n  - {sum_csv}\n  - {raw_csv}\n  - {md_path}")
    print("=" * 94)


if __name__ == "__main__":
    main()
