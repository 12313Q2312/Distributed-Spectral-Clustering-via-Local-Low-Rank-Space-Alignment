"""
阶段 1 自检脚本：数据生成 / 分布式切分 / 锚点采样 / 带宽估计 / 评测指标。
运行：在项目根目录执行  python -m experiments.stage1_check
"""
import numpy as np

from src.data import make_gaussian_blobs, split_data, sample_anchors
from src.kernels import gaussian_kernel, estimate_global_sigma
from src.metrics import (clustering_scores, kernel_block_errors, CostTracker,
                         aggregate_runs, format_mean_std)

SEED = 2026
N, K, d, m, a = 180, 3, 2, 2, 6


def label_count(y, K):
    return np.bincount(y, minlength=K).tolist()


def main():
    rng = np.random.default_rng(SEED)
    np.set_printoptions(precision=4, suppress=True)

    # ---------------- 1. 数据生成 ----------------
    print("=" * 60, "\n【1】合成高斯簇数据")
    X, y, centers = make_gaussian_blobs(N, K, d=d, cluster_std=1.0, rng=rng)
    print(f"X 形状 {X.shape}, y 形状 {y.shape}, 各簇样本数 {label_count(y, K)}")
    print("簇中心:\n", centers)
    D_c = np.linalg.norm(centers[:, None] - centers[None], axis=-1)
    print(f"簇中心最小间距 {D_c[np.triu_indices(K, 1)].min():.3f}（簇内标准差 1.0）")

    # 公共样本池：与私有数据同分布、但完全独立生成（用同一组中心）
    X_pool, y_pool, _ = make_gaussian_blobs(300, K, d=d, centers=centers, rng=rng)

    # ---------------- 2. 分布式切分 ----------------
    print("=" * 60, "\n【2】分布式切分（m=2 与 m=5 各看一下）")
    for mm in (2, 5):
        for mode in ("balanced", "size_imbalanced", "label_skew"):
            dd = split_data(X, y, mm, mode=mode, rng=rng)
            per = [label_count(yi, K) for yi in dd.y_list]
            print(f"m={mm} {mode:16s} 各机器样本数 {dd.sizes.tolist()}  各机器簇分布 {per}")
            # 顺序一致性检查：按机器拼接后的 X 与标签必须与原数据逐行对应
            gidx = np.concatenate(dd.idx_list)
            assert np.allclose(dd.X_global_order, X[gidx])
            assert np.array_equal(dd.y_global_order, y[gidx])
    print("切分不重不漏 + 拼接顺序一致：通过")

    # ---------------- 3. 锚点采样 ----------------
    print("=" * 60, "\n【3】公共锚点采样 (a=6)")
    A, yA = sample_anchors(X_pool, y_pool, a, mode="random", rng=rng)
    print(f"常规采样 A 形状 {A.shape}, 锚点簇分布 {label_count(yA, K)}")
    A2, yA2 = sample_anchors(X_pool, y_pool, a, mode="missing_cluster",
                             missing_cluster=0, rng=rng)
    print(f"漏簇采样(漏簇0) A 形状 {A2.shape}, 锚点簇分布 {label_count(yA2, K)}")
    assert 0 not in yA2

    # ---------------- 4. 全局带宽 ----------------
    print("=" * 60, "\n【4】全局统一带宽 sigma")
    dd = split_data(X, y, m, mode="balanced", rng=rng)
    sigma, local = estimate_global_sigma(dd.X_list, rng=rng)
    print(f"各节点本地平均距离 {local}, 全局 sigma = {sigma:.4f}")
    Kfull = gaussian_kernel(X, X, sigma)
    print(f"全局核矩阵 (仅自检用) 形状 {Kfull.shape}, 对角线全为1: {np.allclose(np.diag(Kfull), 1)}, "
          f"非对角均值 {Kfull[~np.eye(N, dtype=bool)].mean():.4f}, 最小值 {Kfull.min():.2e}")

    # ---------------- 5. 聚类指标 ----------------
    print("=" * 60, "\n【5】ARI / NMI 合理性")
    perm_lab = (y + 1) % K                                  # 标签换个编号
    print("完全正确(换编号):", clustering_scores(y, perm_lab))
    print("完全随机       :", clustering_scores(y, rng.integers(0, K, N)))
    print("全部判成一类   :", clustering_scores(y, np.zeros(N, dtype=int)))

    # ---------------- 6. 核重建误差 ----------------
    print("=" * 60, "\n【6】跨节点核重建误差的三个参照点")
    Xs = dd.X_global_order
    Kg = gaussian_kernel(Xs, Xs, sigma)
    vals, vecs = np.linalg.eigh(Kg)                         # 升序
    vals, vecs = vals[::-1], vecs[:, ::-1]                  # 改成降序
    n1 = dd.sizes[0]

    def split_rows(Phi):
        return [Phi[:n1], Phi[n1:]]

    Phi_exact = vecs * np.sqrt(np.maximum(vals, 0.0))       # 满秩因子 (N, N)
    print("(a) 满秩精确因子      :", kernel_block_errors(dd.X_list, split_rows(Phi_exact), sigma))
    r = K
    Phi_r = vecs[:, :r] * np.sqrt(np.maximum(vals[:r], 0.0))
    print(f"(b) 全局截断秩 r={r}   :", kernel_block_errors(dd.X_list, split_rows(Phi_r), sigma))
    Q, _ = np.linalg.qr(rng.standard_normal((r, r)))        # 随机正交矩阵
    P = split_rows(Phi_r)
    print(f"(c) 机器2随机旋转一下 :", kernel_block_errors(dd.X_list, [P[0], P[1] @ Q], sigma))
    print(f"    全局前10个特征值: {vals[:10]}")

    # ---------------- 7. 开销记账与重复汇总 ----------------
    print("=" * 60, "\n【7】开销记账 + 多次重复汇总")
    ct = CostTracker()
    with ct.timer("local"):
        for Xi in dd.X_list:
            gaussian_kernel(np.vstack([Xi, A]), np.vstack([Xi, A]), sigma)
            ct.add_kernel(len(Xi) + a, len(Xi) + a)
            ct.add_comm((len(Xi) + a) * r)
    ct.add_round()
    print("示例记账:", ct.as_dict())
    print(f"人工核对: sum (n_i+a)^2 = {sum((n + a) ** 2 for n in dd.sizes)}, "
          f"sum (n_i+a)*r = {sum((n + a) * r for n in dd.sizes)}, 集中式 N^2 = {N * N}")
    runs = [{"ARI": v, "NMI": v / 2} for v in (0.9, 1.0, 0.95)]
    agg = aggregate_runs(runs)
    print("汇总示例:", {k: format_mean_std(v) for k, v in agg.items()})
    print("=" * 60, "\n阶段 1 自检全部完成")


if __name__ == "__main__":
    main()
