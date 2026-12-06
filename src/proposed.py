"""
本文方法（阶段 3 + 阶段 4 完整版）：基于局部低秩空间对齐的分布式谱聚类。

流程
  第 0 步：全局统一 K, r, sigma；公共锚点 A (a, d)，要求 a >= r
  第 1 步（节点 i 本地）：X_tilde = [X_i; A] ((n_i+a), d)
           K_i = k(X_tilde, X_tilde) ((n_i+a), (n_i+a))
           截断特征分解取前 r 大 → Phi_i = U_r sqrt(Sigma_r) ((n_i+a), r)
           拆成 Phi_i_X (n_i, r) 与 Phi_i_A (a, r) 上传（唯一 1 轮通信）
  第 2 步（服务器）：选样本最多的节点为参考 ref；对其余节点
           M_i = Phi_i_A^T Phi_ref_A (r, r)，SVD: M_i = W1 diag(Gamma) W2^T
           Q_i = W1 W2^T (r, r)，Phi_i_X_aligned = Phi_i_X Q_i
  第 3 步（服务器）：Phi_hat = vstack(aligned Phi_i_X) (N, r)，隐式 K_hat = Phi_hat Phi_hat^T
  第 4 步（服务器谱聚类，两个版本）：
           - 版本 A (server_sc_explicit): 显式构造 K_hat (N, N)，支持 clip_zero 截零开关，用于小样本核验
           - 版本 B (server_sc_dual)    : O(N r^2) 对偶分解，仅分解 r×r 矩阵 G = Y^T Y，用于大样本扩展
"""
import warnings

import numpy as np
from scipy.sparse.linalg import eigsh

from .kernels import gaussian_kernel
from .metrics import CostTracker
from .spectral import rownorm_kmeans


# ---------------------------------------------------------------------------
# 第 1 步：本地低秩分解（每台机器独立执行）
# ---------------------------------------------------------------------------
def local_factorize(X_i, A, sigma, r, dense_threshold=1000):
    """
    输入  X_i (n_i, d), A (a, d)
    输出  Phi_X (n_i, r), Phi_A (a, r), vals (r,) 降序且已截零的特征值
    """
    n_i, a = len(X_i), len(A)
    X_tilde = np.vstack([X_i, A])                       # (n_i+a, d)，锚点固定放在最后 a 行
    K_i = gaussian_kernel(X_tilde, X_tilde, sigma)      # (n_i+a, n_i+a)
    n_t = n_i + a
    if r > n_t:
        raise ValueError(f"r={r} 超过本地矩阵尺寸 {n_t}")
    if n_t <= dense_threshold:
        vals, vecs = np.linalg.eigh(K_i)                # 升序！
        idx = np.argsort(vals)[::-1][:r]                # 显式取最大的 r 个
    else:
        vals, vecs = eigsh(K_i, k=r, which="LA", v0=np.ones(n_t, dtype=np.float64))        # 只求最大的 r 个（大矩阵）
        idx = np.argsort(vals)[::-1]
    vals, vecs = vals[idx], vecs[:, idx]
    vals = np.maximum(vals, 0.0)                        # 数值误差产生的微小负值截零，防 sqrt(负数)=nan
    Phi = vecs * np.sqrt(vals)[None, :]                 # (n_i+a, r)，等价于 U_r @ diag(sqrt(vals))
    return Phi[:n_i], Phi[n_i:], vals


# ---------------------------------------------------------------------------
# 第 2 步：服务器端正交 Procrustes 对齐 + 双指标健康体检
# ---------------------------------------------------------------------------
def summarize_gamma_health(Gamma_list):
    """
    汇总非参考节点的奇异值健康指标：
      - rot_ratio_min  : min_i (Gamma_i[-2] / Gamma_i[0])，自由旋转风险（越小越危险，r>=2 时有意义）
      - sign_ratio_min : min_i (Gamma_i[-1] / Gamma_i[0])，最末轴翻面风险（sign-flip risk）
    """
    rot_list, sign_list = [], []
    for G in Gamma_list:
        if G is None:
            continue
        g0 = max(float(G[0]), 1e-300)
        sign_list.append(float(G[-1]) / g0)
        rot_list.append(float(G[-2]) / g0 if len(G) >= 2 else float(G[-1]) / g0)
    if not sign_list:
        return {"rot_ratio_min": 1.0, "sign_ratio_min": 1.0}
    return {
        "rot_ratio_min": float(min(rot_list)),
        "sign_ratio_min": float(min(sign_list)),
    }


def procrustes_align(Phi_X_list, Phi_A_list, ref_idx, use_procrustes=True,
                     gamma_ratio_warn=1e-2):
    """
    输入  Phi_X_list[i] (n_i, r), Phi_A_list[i] (a, r), 参考节点 ref_idx
    输出  aligned_X_list[i] (n_i, r), aligned_A_list[i] (a, r),
          Q_list[i] (r, r), Gamma_list[i] (r,)（参考节点自身为 None）

    use_procrustes=False：消融，Q_i = I（直接拿各自的本地坐标硬拼）。
    健康体检：
      - 当 r >= 2 且 Gamma[-2]/Gamma[0] < gamma_ratio_warn 时，最弱二维平面失去锚点钉扎，
        存在严重的“自由旋转风险”，触发警告；
      - Gamma[-1]/Gamma[0] 仅反映最后一维的“翻面风险”，由 summarize_gamma_health 单独记录。
    """
    r = Phi_A_list[ref_idx].shape[1]
    Phi_ref_A = Phi_A_list[ref_idx]
    aligned_X, aligned_A, Q_list, Gamma_list = [], [], [], []
    for i, (PX, PA) in enumerate(zip(Phi_X_list, Phi_A_list)):
        if i == ref_idx:
            Q, Gamma = np.eye(r), None
        else:
            M = PA.T @ Phi_ref_A                         # (r, r) 交叉矩阵
            W1, Gamma, W2_T = np.linalg.svd(M)           # numpy 返回的是 W2 的转置
            Q = W1 @ W2_T if use_procrustes else np.eye(r)
            g0 = max(float(Gamma[0]), 1e-300)
            if use_procrustes and r >= 2:
                rot_ratio = float(Gamma[-2]) / g0
                if rot_ratio < gamma_ratio_warn:
                    warnings.warn(
                        f"节点 {i}: 自由旋转风险 Gamma[-2]/Gamma[0] = {rot_ratio:.2e} < {gamma_ratio_warn:.0e}，"
                        f"至少两个方向缺乏锚点约束，Procrustes 对齐可能不可靠"
                    )
        aligned_X.append(PX @ Q)
        aligned_A.append(PA @ Q)
        Q_list.append(Q)
        Gamma_list.append(Gamma)
    return aligned_X, aligned_A, Q_list, Gamma_list


# ---------------------------------------------------------------------------
# 第 0~3 步总入口
# ---------------------------------------------------------------------------
def proposed_fit(dd, A, sigma, r, use_procrustes=True, ref_idx=None,
                 dense_threshold=1000, gamma_ratio_warn=1e-2):
    """
    输入  dd: DistributedData, A (a, d), 全局 sigma, 截断秩 r
    输出  dict:
      Phi_hat (N, r)            —— 全局低秩表示（只拼私有部分，行顺序同 dd.y_global_order）
      aligned_X_list / aligned_A_list / raw_A_list
      Q_list, Gamma_list, health, ref_idx, local_vals, cost
    """
    a = len(A)
    if a < r:
        raise ValueError(f"锚点数 a={a} < 截断秩 r={r}，Procrustes 欠定")
    if a < 2 * r:
        warnings.warn(f"a={a} < 2r={2 * r}，锚点冗余不足，对齐可能不稳")

    ct = CostTracker()
    Phi_X_list, Phi_A_list, local_vals = [], [], []
    for Xi in dd.X_list:
        with ct.worker_timer():                          # 逐节点独立计时，同时累加进 local 总时间
            PX, PA, vals = local_factorize(Xi, A, sigma, r, dense_threshold)
        ct.add_kernel(len(Xi) + a, len(Xi) + a)
        ct.add_comm((len(Xi) + a) * r)                   # 上传 Phi_i_X 与 Phi_i_A
        Phi_X_list.append(PX)
        Phi_A_list.append(PA)
        local_vals.append(vals)
    ct.add_round()

    with ct.timer("server_align"):
        if ref_idx is None:
            ref_idx = int(np.argmax(dd.sizes))           # 样本最多的节点作参考
        aX, aA, Qs, Gs = procrustes_align(Phi_X_list, Phi_A_list, ref_idx,
                                          use_procrustes, gamma_ratio_warn)
        Phi_hat = np.vstack(aX)                          # (N, r)，不含锚点
        health = summarize_gamma_health(Gs)
    return {"Phi_hat": Phi_hat, "aligned_X_list": aX, "aligned_A_list": aA,
            "raw_A_list": Phi_A_list, "Q_list": Qs, "Gamma_list": Gs,
            "health": health, "ref_idx": ref_idx, "local_vals": local_vals, "cost": ct}


def anchor_residuals(A_list, ref_idx):
    """各非参考节点锚点坐标与参考节点的相对差 ||Phi_i_A - Phi_ref_A||_F / ||Phi_ref_A||_F"""
    ref = A_list[ref_idx]
    return [float(np.linalg.norm(PA - ref) / np.linalg.norm(ref))
            for i, PA in enumerate(A_list) if i != ref_idx]


# ---------------------------------------------------------------------------
# 第 4 步：服务器端谱聚类（版本 A 显式重建版 vs 版本 B 极速对偶版）
# ---------------------------------------------------------------------------
def server_sc_explicit(Phi_hat, K, clip_zero=False, seed=0, n_init=20,
                       dense_threshold=2500):
    """
    版本 A（显式重建版，O(N^2) 内存与计算，仅用于小样本误差核验与大样本内存/耗时对照）：
      1. 显式展开 K_hat = Phi_hat @ Phi_hat.T  (N, N)，统计负边权占比与最小值；
      2. 若 clip_zero=True，则把负边权截断为 0（破坏精确低秩结构，改变度向量）；
      3. 构造 L_sym = D^(-1/2) K_hat D^(-1/2)  (N, N)，取前 K 大特征向量 U_K (N, K)
         （当 N > dense_threshold 时自动切换为 eigsh 只求前 K 个，避免稠密 eigh 卡死）；
      4. 按行 L2 单位化后执行 KMeans(n_init=20)。
    """
    N, r = Phi_hat.shape
    if K > N:
        raise ValueError(f"簇数 K={K} 超过样本总数 N={N}")

    K_raw = Phi_hat @ Phi_hat.T                         # (N, N)
    neg_ratio = float((K_raw < 0.0).mean())
    k_min = float(K_raw.min())

    K_used = np.maximum(K_raw, 0.0) if clip_zero else K_raw
    d = K_used.sum(axis=1)                              # (N,)
    d_min = float(d.min())
    if d_min <= 0.0:
        warnings.warn(f"版本 A 度向量出现非正值 d.min()={d_min:.3e}，已安全截断到 1e-12")
    d_safe = np.maximum(d, 1e-12)

    inv_sqrt = 1.0 / np.sqrt(d_safe)
    L_sym = K_used * inv_sqrt[:, None]
    L_sym *= inv_sqrt[None, :]                          # 原地右乘，省去一份 N×N 临时矩阵

    if N <= dense_threshold:
        L_sym = 0.5 * (L_sym + L_sym.T)                 # 消除浮点舍入非对称
        vals, vecs = np.linalg.eigh(L_sym)              # 升序
        lam_max = float(vals[-1])
        idx = np.argsort(vals)[::-1][:K]
    else:
        vals, vecs = eigsh(L_sym, k=K, which="LA", v0=np.ones(N, dtype=np.float64))      # 大矩阵只求前 K 大代数特征对
        idx = np.argsort(vals)[::-1]
        lam_max = float(vals[idx[0]])

    lam_K = vals[idx]                                   # (K,)
    U_K = vecs[:, idx]                                  # (N, K)
    labels = rownorm_kmeans(U_K, K, seed=seed, n_init=n_init)

    return {
        "labels": labels,
        "U": U_K,
        "eigvals": lam_K,
        "lam_max": lam_max,
        "d": d,
        "d_min": d_min,
        "neg_ratio": neg_ratio,
        "k_min": k_min,
    }


def server_sc_dual(Phi_hat, K, seed=0, n_init=20, pf_warn_tol=1.01):
    """
    版本 B（极速对偶版，O(N r^2) 时间、O(N r) 内存，不展开 N×N 大图）：
      1. 利用结合律算全局度向量 d = Phi_hat @ (Phi_hat^T @ 1)  (N,)，检查 d.min() > 0；
      2. 逐行度归一化 Y = D_safe^(-1/2) Phi_hat  (N, r)，使得 L_sym = Y Y^T；
      3. 分解极小的 r×r 对偶矩阵 G = Y^T Y  (r, r)，取前 K 大特征值 lam_K 与特征向量 V_K (r, K)；
         顺手记录 O(1) 可靠性预警指标 lam_max：若 lam_max > 1.01，说明低秩负旁瓣破坏了非负图上限（出现伪特征值插队）；
      4. 由奇异向量对偶关系还原 U_K = (Y @ V_K) / sqrt(lam_K)  (N, K)，行 L2 单位化后跑 KMeans。
    """
    N, r = Phi_hat.shape
    if K > r:
        raise ValueError(f"版本 B 要求截断秩 r={r} >= 簇数 K={K}")

    col_sum = np.sum(Phi_hat, axis=0)                   # (r,) 先压列和，避免构造 N×N！
    d = Phi_hat @ col_sum                               # (N,) 等价于 (Phi_hat @ Phi_hat.T) @ 1
    d_min = float(d.min())
    if d_min <= 0.0:
        warnings.warn(f"版本 B 度向量出现非正值 d.min()={d_min:.3e}，已安全截断到 1e-12")
    d_safe = np.maximum(d, 1e-12)

    Y = Phi_hat / np.sqrt(d_safe)[:, None]              # (N, r)
    G = Y.T @ Y                                         # (r, r)
    G = 0.5 * (G + G.T)

    vals, vecs = np.linalg.eigh(G)                      # 升序
    lam_max = float(vals[-1])
    if lam_max > pf_warn_tol:
        warnings.warn(
            f"版本 B 检测到最大特征值越界 lam_max={lam_max:.4f} > {pf_warn_tol}，"
            f"低秩负旁瓣已破坏 Perron-Frobenius 上限，可能出现伪特征向量插队"
        )
    idx = np.argsort(vals)[::-1][:K]
    lam_K = vals[idx]                                   # (K,)
    V_K = vecs[:, idx]                                  # (r, K)

    if lam_K.min() <= 1e-12:
        warnings.warn(f"版本 B 前 K 个特征值出现近零值 lam_K.min()={lam_K.min():.3e}，还原特征向量可能退化")
    U_K = (Y @ V_K) / np.sqrt(np.maximum(lam_K, 1e-12))[None, :]   # (N, K)
    labels = rownorm_kmeans(U_K, K, seed=seed, n_init=n_init)

    return {
        "labels": labels,
        "U": U_K,
        "eigvals": lam_K,
        "lam_max": lam_max,
        "d": d,
        "d_min": d_min,
    }


def proposed_sc(dd, K, A, sigma, r, version="B", clip_zero=False,
                use_procrustes=True, ref_idx=None, seed=0, n_init=20,
                dense_threshold=1000, gamma_ratio_warn=1e-2):
    """
    本文方法完整端到端入口（第 0~4 步）：
      version="B" : 默认使用 O(N r^2) 极速对偶版（禁止与 clip_zero=True 同时开启）
      version="A" : 使用 O(N^2) 显式重建版（支持 clip_zero=True/False）
    """
    fit_out = proposed_fit(dd, A, sigma, r, use_procrustes=use_procrustes,
                           ref_idx=ref_idx, dense_threshold=dense_threshold,
                           gamma_ratio_warn=gamma_ratio_warn)
    ct = fit_out["cost"]
    Phi_hat = fit_out["Phi_hat"]

    with ct.timer("server_sc"):
        if version == "B":
            if clip_zero:
                raise ValueError("版本 B 不展开 N×N 核矩阵，无法对逐元素边权做 clip_zero；请改用 version='A'")
            sc_out = server_sc_dual(Phi_hat, K, seed=seed, n_init=n_init)
        elif version == "A":
            sc_out = server_sc_explicit(Phi_hat, K, clip_zero=clip_zero,
                                        seed=seed, n_init=n_init)
        else:
            raise ValueError(f"未知 version={version}，应为 'A' 或 'B'")

    return {**fit_out, **sc_out, "version": version, "clip_zero": clip_zero}
