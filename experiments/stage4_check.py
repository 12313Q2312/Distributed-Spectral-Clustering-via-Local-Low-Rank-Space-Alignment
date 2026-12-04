"""
阶段 4 专项体检脚本：
  【0】两处小更新验证：stratified 分层锚点采样 + 双指标奇异值健康体检（自由旋转 vs 翻面风险）
  【1】版本 A (clip_zero=False) vs 版本 B (极速对偶版) 严格一致性核验（特征值 / 度向量 / 特征子空间 / 聚类标签）
  【2】K_hat 负边权体检 + d.min() 安全裕度 + clip_zero 开关对 ARI / NMI 的影响
       覆盖三档锚点 (stratified / random / missing_cluster) × 两档核宽 (σ×1.0 / σ×0.5)，每组重复 10 次。

运行：python -m experiments.stage4_check
"""
import warnings

import numpy as np
from sklearn.metrics import adjusted_rand_score

from src.data import (make_gaussian_blobs, split_data, sample_anchors,
                      extract_anchors_from_private)
from src.kernels import estimate_global_sigma
from src.metrics import clustering_scores, aggregate_runs, format_mean_std
from src.proposed import (proposed_fit, server_sc_explicit, server_sc_dual,
                          proposed_sc)

SEED = 2026
N, K, d, m, a, r = 180, 3, 2, 2, 6, 3
REPEATS = 10


def subspace_gap(U1, U2):
    """两个列空间的正交投影算子谱范数距离 ||P1 - P2||_2（0 表示完全重合）。"""
    Q1, _ = np.linalg.qr(U1)
    Q2, _ = np.linalg.qr(U2)
    return float(np.linalg.norm(Q1 @ Q1.T - Q2 @ Q2.T, 2))


def col_sign_aligned_diff(U1, U2):
    """消去每列 ±1 符号模糊性后的最大列 L2 误差。"""
    diffs = [min(np.linalg.norm(U1[:, k] - U2[:, k]),
                 np.linalg.norm(U1[:, k] + U2[:, k]))
             for k in range(U1.shape[1])]
    return float(max(diffs))


def make_case(rep, anchor_mode, sigma_scale):
    rng = np.random.default_rng(SEED + rep)
    X, y, centers = make_gaussian_blobs(N, K, d=d, rng=rng)
    Xp, yp, _ = make_gaussian_blobs(300, K, d=d, centers=centers, rng=rng)
    dd = split_data(X, y, m, mode="balanced", rng=rng)
    A, yA = sample_anchors(Xp, yp, a, mode=anchor_mode, missing_cluster=0, rng=rng)
    sigma, _ = estimate_global_sigma(dd.X_list, sigma_scale=sigma_scale, rng=rng)
    return dd, A, yA, sigma


def check_updates():
    print("=" * 78)
    print("【0】两处小更新自检：分层锚点采样 (stratified) + 双指标奇异值体检")
    rng = np.random.default_rng(SEED)
    X, y, centers = make_gaussian_blobs(N, K, d=d, rng=rng)
    Xp, yp, _ = make_gaussian_blobs(300, K, d=d, centers=centers, rng=rng)

    A6, yA6 = sample_anchors(Xp, yp, a=6, mode="stratified", rng=rng)
    A7, yA7 = sample_anchors(Xp, yp, a=7, mode="stratified", rng=rng)
    c6 = np.bincount(yA6, minlength=K).tolist()
    c7 = np.bincount(yA7, minlength=K).tolist()
    print(f"公共池 stratified: a=6 簇分布 {c6} (应全为 2)；a=7 簇分布 {c7} (余数随机分配)")
    assert c6 == [2, 2, 2] and sorted(c7) == [2, 2, 3]

    dd = split_data(X, y, m, rng=rng)
    dd2, Ap, yAp = extract_anchors_from_private(dd, a=6, mode="stratified", rng=rng)
    cp = np.bincount(yAp, minlength=K).tolist()
    print(f"私有集 stratified: a=6 簇分布 {cp}，剩余私有点总数 {dd2.sizes.sum()} (应为 {N - 6})")
    assert cp == [2, 2, 2] and dd2.sizes.sum() == N - 6
    print("分层锚点采样验证：通过")


def run_stage4_diagnostics():
    print("=" * 78)
    print("【1】版本 A (clip_zero=False) 与 版本 B (极速对偶版) 严格一致性核验")
    print("    测试范围：3 种锚点模式 × 2 种核宽 × 10 次重复 = 共 60 组独立实验")

    eig_diffs, deg_diffs, sub_gaps, col_diffs, label_aris, exact_eq = [], [], [], [], [], []
    scenario_stats = {}

    for scale in (1.0, 0.5):
        for mode in ("stratified", "random", "missing_cluster"):
            recs = []
            rot_warns = 0
            for rep in range(REPEATS):
                dd, A, yA, sigma = make_case(rep, mode, scale)
                yt = dd.y_global_order

                with warnings.catch_warnings(record=True) as wl:
                    warnings.simplefilter("always")
                    fit = proposed_fit(dd, A, sigma, r, use_procrustes=True)
                rot_warns += sum("自由旋转风险" in str(w.message) for w in wl)

                Phi_hat = fit["Phi_hat"]
                out_A_raw = server_sc_explicit(Phi_hat, K, clip_zero=False, seed=rep)
                out_A_clip = server_sc_explicit(Phi_hat, K, clip_zero=True, seed=rep)
                out_B = server_sc_dual(Phi_hat, K, seed=rep)

                # --- 一致性统计 ---
                eig_diffs.append(float(np.max(np.abs(out_A_raw["eigvals"] - out_B["eigvals"]))))
                deg_diffs.append(float(np.max(np.abs(out_A_raw["d"] - out_B["d"]))))
                sub_gaps.append(subspace_gap(out_A_raw["U"], out_B["U"]))
                col_diffs.append(col_sign_aligned_diff(out_A_raw["U"], out_B["U"]))
                label_aris.append(float(adjusted_rand_score(out_A_raw["labels"], out_B["labels"])))
                exact_eq.append(bool(np.array_equal(out_A_raw["labels"], out_B["labels"])))

                # --- 负边权、度向量与 clip_zero 影响统计 ---
                sc_B = clustering_scores(yt, out_B["labels"])
                sc_A0 = clustering_scores(yt, out_A_raw["labels"])
                sc_A1 = clustering_scores(yt, out_A_clip["labels"])
                recs.append({
                    "neg_pct": 100.0 * out_A_raw["neg_ratio"],
                    "k_min": out_A_raw["k_min"],
                    "d_min_raw": out_A_raw["d_min"],
                    "d_min_clip": out_A_clip["d_min"],
                    "ARI_B": sc_B["ARI"],
                    "NMI_B": sc_B["NMI"],
                    "ARI_A0": sc_A0["ARI"],
                    "NMI_A0": sc_A0["NMI"],
                    "ARI_A1": sc_A1["ARI"],
                    "NMI_A1": sc_A1["NMI"],
                    "rot_ratio": fit["health"]["rot_ratio_min"],
                    "sign_ratio": fit["health"]["sign_ratio_min"],
                })
            scenario_stats[(scale, mode)] = (recs, rot_warns)

    print(f"  - 前 K 个特征值最大绝对差 max|lam_A - lam_B| : {max(eig_diffs):.3e}")
    print(f"  - 全局度向量最大绝对差   max|d_A - d_B|     : {max(deg_diffs):.3e}")
    print(f"  - 特征子空间最大距离     max||P_A - P_B||_2 : {max(sub_gaps):.3e}")
    print(f"  - 消符号后单列最大误差   max||u_A ± u_B||_2 : {max(col_diffs):.3e}")
    print(f"  - 聚类划分一致性 ARI(labels_A, labels_B) == 1.0 : {sum(ar == 1.0 for ar in label_aris)}/60 "
          f"(最低 {min(label_aris):.6f})")
    print(f"  - 标签数组逐元素完全相等 labels_A == labels_B    : {sum(exact_eq)}/60")

    # 顺手核验端到端接口 proposed_sc
    dd0, A0, _, sig0 = make_case(0, "stratified", 1.0)
    e2e_B = proposed_sc(dd0, K, A0, sig0, r, version="B", seed=0)
    e2e_A = proposed_sc(dd0, K, A0, sig0, r, version="A", clip_zero=False, seed=0)
    assert adjusted_rand_score(e2e_B["labels"], e2e_A["labels"]) == 1.0

    print("\n" + "=" * 78)
    print("【2】K_hat 负边权占比、度向量下界 d.min() 与 clip_zero 开关对比（每组 10 次）")
    for scale in (1.0, 0.5):
        print(f"\n--- 核宽设置: σ×{scale} ---")
        print(f"{'锚点模式':<16}{'负元素占比(%)':>16}{'最深负值 k_min':>16}{'全局最低 d.min':>15}"
              f"{'G[-2]/G[0]':>15}{'G[-1]/G[0]':>15}{'自由旋转警告':>12}")
        for mode in ("stratified", "random", "missing_cluster"):
            recs, rwarn = scenario_stats[(scale, mode)]
            g = aggregate_runs(recs)
            worst_kmin = min(x["k_min"] for x in recs)
            worst_dmin = min(x["d_min_raw"] for x in recs)
            print(f"{mode:<16}"
                  f"{format_mean_std(g['neg_pct'], 2):>16}"
                  f"{worst_kmin:>16.4f}"
                  f"{worst_dmin:>15.2f}"
                  f"{format_mean_std(g['rot_ratio'], 3):>15}"
                  f"{format_mean_std(g['sign_ratio'], 3):>15}"
                  f"{f'{rwarn}/10':>12}")

        print(f"\n{'锚点模式':<16}{'版本B ARI':>18}{'版本A(不截零) ARI':>20}{'版本A(截零) ARI':>18}"
              f"{'版本B NMI':>18}{'版本A(截零) NMI':>18}")
        for mode in ("stratified", "random", "missing_cluster"):
            recs, _ = scenario_stats[(scale, mode)]
            g = aggregate_runs(recs)
            print(f"{mode:<16}"
                  f"{format_mean_std(g['ARI_B'], 4):>18}"
                  f"{format_mean_std(g['ARI_A0'], 4):>20}"
                  f"{format_mean_std(g['ARI_A1'], 4):>18}"
                  f"{format_mean_std(g['NMI_B'], 4):>18}"
                  f"{format_mean_std(g['NMI_A1'], 4):>18}")

    print("\n" + "=" * 78)
    print("阶段 4 专项体检全部完成")


def main():
    np.set_printoptions(precision=4, suppress=True)
    check_updates()
    run_stage4_diagnostics()


if __name__ == "__main__":
    main()
