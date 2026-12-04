"""
核函数工具：高斯核计算 + 全局一致带宽 sigma 估计（第 0 步）。
"""
import numpy as np
from scipy.spatial.distance import cdist, pdist


def gaussian_kernel(X, Y, sigma):
    """
    高斯核 K[p, q] = exp(-||x_p - y_q||^2 / (2 sigma^2))

    X : (n1, d), Y : (n2, d)  ->  K : (n1, n2)
    用 cdist 直接得到 (n1, n2) 平方距离，避免 (n1, n2, d) 的三维广播爆内存。
    """
    sq = cdist(X, Y, metric="sqeuclidean")
    return np.exp(-sq / (2.0 * sigma ** 2))


def local_mean_distance(X_i, max_samples=2000, rng=None):
    """
    单台机器本地执行：本地点两两欧氏距离的平均值（标量）。
    本地点太多时随机子采样 max_samples 个点估计，避免 O(n^2) 内存。
    """
    n = len(X_i)
    if n < 2:
        raise ValueError("本地样本少于 2 个，无法估计平均距离")
    if n > max_samples:
        rng = np.random.default_rng() if rng is None else rng
        X_i = X_i[rng.choice(n, size=max_samples, replace=False)]
    return float(pdist(X_i, metric="euclidean").mean())


def estimate_global_sigma(X_list, sigma_scale=1.0, weighted=True,
                          max_samples=2000, rng=None):
    """
    第 0 步：各节点上报 (本地平均欧氏距离, 本地样本数 n_i)，即每台 1 个浮点 + 1 个整数；
    服务器按 n_i 加权平均得到 global_mean，返回 sigma = sigma_scale * global_mean。

    sigma_scale < 1 → 核更“尖锐”（只认近邻）；> 1 → 核更“平滑”（整张图更糊）。
    weighted=False 时退化为简单平均（仅用于对照）。

    返回 sigma, 各节点本地均值数组 (m,)
    """
    local = np.array([local_mean_distance(Xi, max_samples, rng) for Xi in X_list])
    n = np.array([len(Xi) for Xi in X_list], dtype=float)
    global_mean = float(np.sum(n * local) / n.sum()) if weighted else float(local.mean())
    return float(sigma_scale * global_mean), local
