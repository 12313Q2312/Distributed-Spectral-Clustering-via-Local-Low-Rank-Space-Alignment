"""
阶段 2 自检：3 处小改动验证 + 三个基线在标杆设置下的表现。
运行：python -m experiments.stage2_check
"""
import warnings

import numpy as np

from src.data import (make_gaussian_blobs, split_data, sample_anchors,
                      extract_anchors_from_private)
from src.kernels import estimate_global_sigma, gaussian_kernel
from src.metrics import clustering_scores, kernel_block_errors, aggregate_runs, format_mean_std
from src.baselines import centralized_sc, nystrom_sc, dml_sc
from src.spectral import topk_dense, topk_factor

SEED = 2026
N, K, d, m, a, r = 180, 3, 2, 2, 6, 3
REPEATS = 10


def subspace_gap(U1, U2):
    """两个列空间的距离：||P1 - P2||_2（0 表示完全相同）"""
    Q1, _ = np.linalg.qr(U1)
    Q2, _ = np.linalg.qr(U2)
    return float(np.linalg.norm(Q1 @ Q1.T - Q2 @ Q2.T, 2))


def check_small_changes():
    print("=" * 70, "\n【0】三处小改动自检")
    rng = np.random.default_rng(SEED)
    X, y, centers = make_gaussian_blobs(N, K, d=d, rng=rng)
    dd = split_data(X, y, 2, mode="size_imbalanced", rng=rng)
    s_w, loc = estimate_global_sigma(dd.X_list, weighted=True)
    s_s, _ = estimate_global_sigma(dd.X_list, weighted=False)
    s_h, _ = estimate_global_sigma(dd.X_list, sigma_scale=0.5)
    print(f"节点样本数 {dd.sizes.tolist()}, 本地均距 {loc}")
    print(f"加权 sigma={s_w:.4f}  简单平均={s_s:.4f}  加权×0.5={s_h:.4f}")
    manual = np.sum(dd.sizes * loc) / dd.sizes.sum()
    assert np.isclose(s_w, manual) and np.isclose(s_h, 0.5 * manual)

    dd2, A, yA = extract_anchors_from_private(dd, a, rng=rng)
    pub = set(np.concatenate(dd.idx_list)) - set(np.concatenate(dd2.idx_list))
    print(f"私有抽锚: 抽前 {dd.sizes.tolist()} → 抽后 {dd2.sizes.tolist()}, "
          f"被移出的点数 {len(pub)}, 锚点簇分布 {np.bincount(yA, minlength=K).tolist()}")
    assert len(pub) == a and dd2.sizes.sum() == N - a
    assert np.allclose(np.sort(A, axis=0), np.sort(X[sorted(pub)], axis=0))
    _, _, yA3 = extract_anchors_from_private(dd, a, mode="missing_cluster", rng=rng)
    assert 0 not in yA3
    print("三处改动：通过")


def check_factor_vs_dense():
    print("=" * 70, "\n【1】对偶分解 topk_factor vs 显式 topk_dense 对拍（用 Nyström 因子）")
    rng = np.random.default_rng(SEED + 99)
    X, y, centers = make_gaussian_blobs(N, K, d=d, rng=rng)
    dd = split_data(X, y, m, rng=rng)
    sigma, _ = estimate_global_sigma(dd.X_list)
    Xp, yp, _ = make_gaussian_blobs(300, K, d=d, centers=centers, rng=rng)
    A, _ = sample_anchors(Xp, yp, a, rng=rng)
    out = nystrom_sc(dd, K, sigma, A)
    Phi = np.vstack(out["Phi_list"])
    U_f, lam_f, d_f = topk_factor(Phi, K)
    U_d, lam_d, d_d = topk_dense(Phi @ Phi.T, K)
    print(f"特征值 对偶 {lam_f}  显式 {lam_d}")
    print(f"子空间差距 ||P1-P2||_2 = {subspace_gap(U_f, U_d):.2e}, 度向量最大差 {np.abs(d_f - d_d).max():.2e}")


def run_benchmark(anchor_mode, sigma_scale):
    rows = {}
    for rep in range(REPEATS):
        rng = np.random.default_rng(SEED + rep)
        X, y, centers = make_gaussian_blobs(N, K, d=d, rng=rng)
        Xp, yp, _ = make_gaussian_blobs(300, K, d=d, centers=centers, rng=rng)
        dd = split_data(X, y, m, mode="balanced", rng=rng)
        A, _ = sample_anchors(Xp, yp, a, mode=anchor_mode, missing_cluster=0, rng=rng)
        sigma, _ = estimate_global_sigma(dd.X_list, sigma_scale=sigma_scale, rng=rng)
        yt = dd.y_global_order

        methods = {
            "集中式(上界)": lambda: centralized_sc(dd, K, sigma, seed=rep),
            f"Nyström(L=A,l={a})": lambda: nystrom_sc(dd, K, sigma, A, seed=rep),
            f"Nyström(L=A,秩{r})": lambda: nystrom_sc(dd, K, sigma, A, rank=r, seed=rep),
            "DML(每节点20代表点)": lambda: dml_sc(dd, K, sigma, n_codewords=20, seed=rep),
        }
        for name, fn in methods.items():
            with warnings.catch_warnings(record=True) as wlist:
                warnings.simplefilter("always")
                out = fn()
            rec = clustering_scores(yt, out["labels"])
            if "Phi_list" in out:
                rec["跨节点误差"] = kernel_block_errors(dd.X_list, out["Phi_list"], sigma)["cross"]
            else:
                rec["跨节点误差"] = 0.0 if name.startswith("集中式") else np.nan
            c = out["cost"].as_dict()
            rec.update({"相似度对数": c["kernel_pairs"], "通信浮点": c["comm_floats"],
                        "时间ms": 1000 * c["time_total"], "警告数": len(wlist)})
            rows.setdefault(name, []).append(rec)

    print(f"\n锚点模式={anchor_mode}, sigma_scale={sigma_scale}, 重复 {REPEATS} 次 (均值 ± 标准差)")
    print(f"{'方法':<22}{'ARI':>18}{'NMI':>18}{'跨节点误差':>18}{'相似度对数':>10}{'通信浮点':>9}{'时间ms':>9}{'警告':>5}")
    for name, recs in rows.items():
        g = aggregate_runs(recs)
        print(f"{name:<20}{format_mean_std(g['ARI'], 3):>20}{format_mean_std(g['NMI'], 3):>18}"
              f"{format_mean_std(g['跨节点误差'], 3):>18}{g['相似度对数'][0]:>12.0f}"
              f"{g['通信浮点'][0]:>10.0f}{g['时间ms'][0]:>9.1f}{g['警告数'][0]:>5.0f}")


def main():
    np.set_printoptions(precision=4, suppress=True)
    check_small_changes()
    check_factor_vs_dense()
    print("=" * 70, "\n【2】标杆设置 N=180, K=3, m=2, a=6, r=3")
    for scale in (1.0, 0.5):
        for mode in ("random", "missing_cluster"):
            run_benchmark(mode, scale)
    print("=" * 70, "\n阶段 2 自检完成")


if __name__ == "__main__":
    main()
