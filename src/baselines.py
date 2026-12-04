"""
对照基线（阶段 2）：
  ① centralized_sc : 集中式谱聚类（把原始数据全收上来，精度上界，不满足“不集中数据”）
  ② nystrom_sc     : Nyström 谱聚类（共享地标点 L，各节点只算 n_i×l 的核块）
  ③ dml_sc         : DML 代表点法（各节点本地 KMeans 出代表点，服务器对代表点做谱聚类）

统一接口：输入 DistributedData（及 sigma 等），返回 dict:
  labels : (N,) 按“机器顺序拼接”的预测标签，与 dd.y_global_order 对齐
  cost   : CostTracker
  其余为诊断信息。
"""
import numpy as np
from sklearn.cluster import KMeans

from .kernels import gaussian_kernel
from .metrics import CostTracker
from .spectral import topk_dense, topk_factor, rownorm_kmeans


# ---------------------------------------------------------------------------
# ① 集中式谱聚类（上界）
# ---------------------------------------------------------------------------
def centralized_sc(dd, K, sigma, seed=0):
    """
    各节点上传原始数据 X_i (n_i, d) → 服务器拼成 X (N, d)
    → 全局核 S (N, N) → L_sym 前 K 个特征向量 U (N, K) → 行单位化 + KMeans
    """
    ct = CostTracker()
    with ct.timer("server"):
        X = np.vstack(dd.X_list)                        # (N, d)
        ct.add_comm(X.size)                            # 上传全部原始坐标
        ct.add_round()
        S = gaussian_kernel(X, X, sigma)               # (N, N)
        ct.add_kernel(len(X), len(X))
        U, vals, d = topk_dense(S, K)
        labels = rownorm_kmeans(U, K, seed)
    return {"labels": labels, "cost": ct, "eigvals": vals}


# ---------------------------------------------------------------------------
# ② Nyström 谱聚类
# ---------------------------------------------------------------------------
def nystrom_sc(dd, K, sigma, landmarks, rank=None, seed=0, eps=1e-10):
    """
    landmarks L : (l, d) 所有节点共享的地标点（默认就用本文同一套公共锚点 A，预算对齐）

    服务器：W = k(L, L) (l, l)，特征分解 W = U_W Λ U_W^T，保留 Λ > eps*max 的部分
            （可再截断到 rank），广播投影矩阵 P = U_W Λ^{-1/2}  (l, k)
    节点 i：C_i = k(X_i, L) (n_i, l)，Phi_i = C_i @ P  (n_i, k)，上传 Phi_i
    服务器：Phi = vstack(Phi_i) (N, k)，隐式 S_hat = Phi Phi^T = C W^+ C^T，
            用 k×k 对偶分解取前 K 个特征向量。

    说明：P 只依赖公共地标点，各节点用同一个 P，所以坐标天然一致，不需要对齐。
    （若各节点自己也知道 L 和 sigma，P 可本地算出，下发量可省；这里保守计入。）
    """
    ct = CostTracker()
    L = np.asarray(landmarks)
    l = len(L)
    with ct.timer("server_prep"):
        W = gaussian_kernel(L, L, sigma)                # (l, l)
        ct.add_kernel(l, l)
        lam, UW = np.linalg.eigh(W)
        order = np.argsort(lam)[::-1]                   # eigh 升序 → 改降序
        lam, UW = lam[order], UW[:, order]
        keep = lam > eps * lam[0]                       # 伪逆：丢掉近零特征值，防 1/sqrt(0) 爆炸
        if rank is not None:
            keep[rank:] = False
        P = UW[:, keep] / np.sqrt(lam[keep])[None, :]   # (l, k)
        k = P.shape[1]
    Phi_list = []
    for Xi in dd.X_list:
        with ct.worker_timer():
            Ci = gaussian_kernel(Xi, L, sigma)          # (n_i, l)
            Phi_i = Ci @ P                              # (n_i, k)
        ct.add_kernel(len(Xi), l)
        Phi_list.append(Phi_i)
        ct.add_comm(len(Xi) * k)
    ct.add_comm(l * k * len(dd.X_list))                 # 下发 P 给每个节点
    ct.add_round()
    with ct.timer("server"):
        Phi = np.vstack(Phi_list)                       # (N, k)
        U, vals, d = topk_factor(Phi, K)
        labels = rownorm_kmeans(U, K, seed)
    return {"labels": labels, "cost": ct, "Phi_list": Phi_list, "rank_used": k,
            "d_min": float(d.min()), "eigvals": vals}


# ---------------------------------------------------------------------------
# ③ DML 代表点法
# ---------------------------------------------------------------------------
def dml_sc(dd, K, sigma, n_codewords=20, seed=0):
    """
    节点 i：本地 KMeans 得到 c_i = min(n_codewords, n_i) 个代表点 Z_i (c_i, d)，
            上传 Z_i（代表点 = 局部样本均值，信息量比原始点少，但不是零泄露）
    服务器：Z = vstack(Z_i) (C, d)，C = sum c_i；对 Z 做集中式谱聚类得到代表点标签 (C,)，
            把每个代表点的标签下发回去（C 个数）
    节点 i：每个私有点继承其所属代表点的标签。
    一次“上传-下发”记为 1 轮。
    """
    ct = CostTracker()
    Z_list, assign_list = [], []
    for i, Xi in enumerate(dd.X_list):
        c = min(n_codewords, len(Xi))
        with ct.worker_timer():
            km = KMeans(n_clusters=c, n_init=3, random_state=seed + i).fit(Xi)
        Z_list.append(km.cluster_centers_)              # (c_i, d)
        assign_list.append(km.labels_)                  # (n_i,)
        ct.add_comm(km.cluster_centers_.size)
    with ct.timer("server"):
        Z = np.vstack(Z_list)                           # (C, d)
        S = gaussian_kernel(Z, Z, sigma)                # (C, C)
        ct.add_kernel(len(Z), len(Z))
        U, vals, d = topk_dense(S, K)
        z_labels = rownorm_kmeans(U, K, seed)           # (C,)
        ct.add_comm(len(Z))                             # 下发代表点标签
        ct.add_round()
    offsets = np.concatenate([[0], np.cumsum([len(z) for z in Z_list])])
    labels = np.concatenate([z_labels[offsets[i] + asg] for i, asg in enumerate(assign_list)])
    return {"labels": labels, "cost": ct, "n_codewords_total": len(Z)}
