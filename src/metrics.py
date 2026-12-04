"""
评测模块：聚类指标、核矩阵重建误差、开销记账（相似度对数/通信量/时间）、多次重复汇总。
"""
import time
from contextlib import contextmanager

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from .kernels import gaussian_kernel


# ---------------------------------------------------------------------------
# 1. 聚类指标
# ---------------------------------------------------------------------------
def clustering_accuracy(y_true, y_pred):
    """基于匈牙利算法 (linear_sum_assignment) 的最优二分图匹配聚类准确率 ACC（满足标签置换不变性）。"""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true 形状 {y_true.shape} 与 y_pred 形状 {y_pred.shape} 不一致")
    n = len(y_true)
    if n == 0:
        return 1.0
    _, yt = np.unique(y_true, return_inverse=True)
    _, yp = np.unique(y_pred, return_inverse=True)
    dim = max(int(yt.max()) + 1, int(yp.max()) + 1)
    conf = np.zeros((dim, dim), dtype=np.int64)
    np.add.at(conf, (yt, yp), 1)
    row_ind, col_ind = linear_sum_assignment(conf.max() - conf)
    return float(conf[row_ind, col_ind].sum() / n)


def clustering_scores(y_true, y_pred):
    """ACC、ARI 与 NMI。三者均与预测簇编号的任意置换无关。"""
    return {
        "ACC": clustering_accuracy(y_true, y_pred),
        "ARI": float(adjusted_rand_score(y_true, y_pred)),
        "NMI": float(normalized_mutual_info_score(y_true, y_pred)),
    }


# ---------------------------------------------------------------------------
# 2. 核矩阵重建误差（分块计算，不构造 N×N 大矩阵）
# ---------------------------------------------------------------------------
def kernel_block_errors(X_list, Phi_list, sigma):
    """
    真实全局核 K 与近似 K_hat = Phi Phi^T 的分块相对误差。

    X_list[i]   : (n_i, d)  第 i 台机器的私有数据
    Phi_list[i] : (n_i, r)  第 i 台机器（已对齐的）低秩坐标

    返回
    ----
    cross : 跨节点块 (i != j) 的相对 Frobenius 误差
            sqrt(sum_{i!=j} ||K_ij - K_hat_ij||^2) / sqrt(sum_{i!=j} ||K_ij||^2)
            —— 这是本文最关心的量：对齐好坏只体现在跨节点块上。
    within: 节点内块 (i == j) 的相对误差（反映截断秩 r 的近似损失）
    full  : 整个 N×N 矩阵的相对误差
    """
    m = len(X_list)
    num = {"cross": 0.0, "within": 0.0}
    den = {"cross": 0.0, "within": 0.0}
    for i in range(m):
        for j in range(i, m):
            K_ij = gaussian_kernel(X_list[i], X_list[j], sigma)   # (n_i, n_j)
            Kh_ij = Phi_list[i] @ Phi_list[j].T                     # (n_i, n_j)
            diff2 = np.sum((K_ij - Kh_ij) ** 2)
            true2 = np.sum(K_ij ** 2)
            key = "within" if i == j else "cross"
            w = 1.0 if i == j else 2.0       # 只算了上三角，跨节点块对称计两次
            num[key] += w * diff2
            den[key] += w * true2
    out = {}
    for key in ("cross", "within"):
        out[key] = float(np.sqrt(num[key] / den[key])) if den[key] > 0 else float("nan")
    out["full"] = float(np.sqrt((num["cross"] + num["within"]) /
                                (den["cross"] + den["within"])))
    return out


# ---------------------------------------------------------------------------
# 3. 开销记账
# ---------------------------------------------------------------------------
class CostTracker:
    """
    统一的开销记账口径（所有方法必须用同一口径，才能公平对比）：

    - kernel_pairs : 相似度（核函数）计算的样本对数 = 计算的核矩阵元素个数，
                     按完整矩阵 rows*cols 计，不利用对称性打折（各方法一视同仁）。
    - comm_floats  : 机器 <-> 服务器之间传输的浮点数个数（上行 + 下行），
                     不计全局常量（K, r, sigma 等标量）以外的元数据。
    - comm_rounds  : 通信轮数（一次“上传-下发”算 1 轮）。
    - times        : 各阶段耗时（秒）。
    """

    def __init__(self):
        self.kernel_pairs = 0
        self.max_node_pairs = 0
        self.comm_floats = 0
        self.comm_rounds = 0
        self.times = {}
        self.worker_times = []

    def add_kernel(self, n_rows, n_cols):
        pairs = int(n_rows) * int(n_cols)
        self.kernel_pairs += pairs
        if pairs > self.max_node_pairs:
            self.max_node_pairs = pairs

    def add_comm(self, n_floats):
        self.comm_floats += int(n_floats)

    def add_round(self, k=1):
        self.comm_rounds += int(k)

    @contextmanager
    def timer(self, name):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.times[name] = self.times.get(name, 0.0) + time.perf_counter() - t0

    @contextmanager
    def worker_timer(self):
        """记录单个分布式节点的本地计算耗时，同时累加进 times['local']。"""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            self.worker_times.append(dt)
            self.times["local"] = self.times.get("local", 0.0) + dt

    @property
    def max_worker_time(self):
        return float(max(self.worker_times)) if self.worker_times else 0.0

    @property
    def server_time(self):
        return float(sum(v for k, v in self.times.items() if k.startswith("server")))

    @property
    def parallel_time(self):
        """模拟分布式并行墙钟时间 = 单节点最大耗时 + 服务器耗时。"""
        return self.max_worker_time + self.server_time

    @property
    def total_time(self):
        return float(sum(self.times.values()))

    def as_dict(self):
        d = {"kernel_pairs": self.kernel_pairs,
             "max_node_pairs": self.max_node_pairs,
             "comm_floats": self.comm_floats,
             "comm_rounds": self.comm_rounds,
             "time_max_worker": self.max_worker_time,
             "time_server": self.server_time,
             "time_parallel": self.parallel_time,
             "time_total": self.total_time}
        for k, v in self.times.items():
            d[f"time_{k}"] = v
        return d


# ---------------------------------------------------------------------------
# 4. 多次重复汇总
# ---------------------------------------------------------------------------
def aggregate_runs(run_dicts):
    """
    run_dicts: 每次重复得到的指标字典列表（键相同）。
    返回 {指标: (均值, 标准差)}，标准差为样本标准差 ddof=1（只跑 1 次时记 0）。
    """
    keys = run_dicts[0].keys()
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in run_dicts], dtype=float)
        std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        out[k] = (float(vals.mean()), std)
    return out


def format_mean_std(ms, digits=4):
    mean, std = ms
    return f"{mean:.{digits}f} ± {std:.{digits}f}"
