"""
共享的谱嵌入工具（各方法共用同一套“取特征向量 + 行单位化 + KMeans”流程，保证公平）。

- topk_dense    : 给定显式相似度矩阵 S (n, n)，求 L_sym = D^-1/2 S D^-1/2 前 K 大特征向量
- topk_factor   : 给定低秩因子 Phi (n, k)（S ≈ Phi Phi^T），不展开 n×n，用 k×k 对偶分解
                  （与本文第 4 步版本 B 同一数学；阶段 4 会与显式版逐项对拍）
- rownorm_kmeans: 行 L2 单位化后跑 KMeans(n_init=20)
"""
import warnings

import numpy as np
from scipy.sparse.linalg import eigsh
from sklearn.cluster import KMeans


def topk_dense(S, K, dense_threshold=2500):
    """
    S: (n, n) 对称相似度矩阵 -> U: (n, K), 特征值 (K,) 降序, 度向量 d (n,)
    当 n > dense_threshold 时自动切换为 Lanczos 迭代 eigsh 只求前 K 大特征对，避免 O(n^3) 卡死。
    """
    n = len(S)
    d = S.sum(axis=1)
    if d.min() <= 0:
        warnings.warn(f"度向量出现非正值 d.min()={d.min():.3e}，已截断到 1e-12")
    inv_sqrt = 1.0 / np.sqrt(np.maximum(d, 1e-12))
    L = S * inv_sqrt[:, None]
    L *= inv_sqrt[None, :]                       # 原地右乘，省去一份 N×N 临时矩阵内存
    if n <= dense_threshold:
        L = 0.5 * (L + L.T)
        vals, vecs = np.linalg.eigh(L)           # eigh 返回【升序】
        idx = np.argsort(vals)[::-1][:K]
    else:
        vals, vecs = eigsh(L, k=K, which="LA")   # 只求最大代数特征值对应的前 K 个
        idx = np.argsort(vals)[::-1]
    return vecs[:, idx], vals[idx], d


def topk_factor(Phi, K):
    """
    Phi: (n, k), 隐式 S = Phi Phi^T。返回 U: (n, K), 特征值 (K,), 度向量 d (n,)
    复杂度 O(n k^2)，不构造 n×n。
    """
    d = Phi @ Phi.sum(axis=0)                    # (n,)  = S @ 1
    if d.min() <= 0:
        warnings.warn(f"度向量出现非正值 d.min()={d.min():.3e}，已截断到 1e-12")
    Y = Phi / np.sqrt(np.maximum(d, 1e-12))[:, None]   # (n, k)
    G = Y.T @ Y                                  # (k, k)，与 Y Y^T 共享非零特征值
    lam, V = np.linalg.eigh(0.5 * (G + G.T))
    idx = np.argsort(lam)[::-1][:K]
    lam_K, V_K = lam[idx], V[:, idx]
    U = (Y @ V_K) / np.sqrt(np.maximum(lam_K, 1e-12))[None, :]
    return U, lam_K, d


def rownorm_kmeans(U, K, seed=0, n_init=20):
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    U_n = U / np.maximum(norms, 1e-12)          # 防止零行除零
    km = KMeans(n_clusters=K, n_init=n_init, random_state=seed)
    return km.fit_predict(U_n)
