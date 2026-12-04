"""
数据模块：合成高斯簇生成、分布式切分、公共锚点采样。

约定：
- 所有随机性都通过 numpy Generator（rng）传入，保证可复现。
- 分布式切分返回的是“全局下标列表”，第 i 台机器的数据为 X[idx_list[i]]。
  后续服务器纵向拼接 Phi_hat 时，行顺序 = np.concatenate(idx_list) 的顺序，
  评测时必须用同样顺序重排真实标签（见 DistributedData.y_global_order）。
"""
from dataclasses import dataclass, field

import numpy as np
from sklearn.datasets import make_circles, make_moons


# ---------------------------------------------------------------------------
# 1. 合成高斯簇数据
# ---------------------------------------------------------------------------
def make_centers(K, d, rng, box=10.0, min_dist=6.0, max_tries=10000):
    """在 [-box, box]^d 内随机放 K 个簇中心，要求两两距离 >= min_dist（拒绝采样）。"""
    centers = []
    tries = 0
    while len(centers) < K:
        tries += 1
        if tries > max_tries:
            raise RuntimeError("放不下这么多相互远离的中心：请调大 box 或调小 min_dist")
        c = rng.uniform(-box, box, size=d)
        if all(np.linalg.norm(c - c0) >= min_dist for c0 in centers):
            centers.append(c)
    return np.asarray(centers)  # (K, d)


def make_gaussian_blobs(N, K, d=2, cluster_std=1.0, centers=None, rng=None,
                        box=10.0, min_dist=6.0):
    """
    生成各簇样本数尽量相等的各向同性高斯簇。

    返回
    ----
    X : (N, d)   样本
    y : (N,)     真实簇标签 0..K-1
    centers : (K, d)
    """
    rng = np.random.default_rng() if rng is None else rng
    if centers is None:
        centers = make_centers(K, d, rng, box=box, min_dist=min_dist)
    centers = np.asarray(centers, dtype=float)
    assert centers.shape == (K, d), f"centers 形状应为 {(K, d)}，实际 {centers.shape}"

    sizes = np.full(K, N // K)
    sizes[: N % K] += 1                      # 余数分给前几个簇
    X = np.vstack([centers[k] + cluster_std * rng.standard_normal((sizes[k], d))
                   for k in range(K)])
    y = np.repeat(np.arange(K), sizes)
    perm = rng.permutation(N)                # 打乱，避免“按簇排好序”带来的隐性便利
    return X[perm], y[perm], centers


def make_two_moons(N, noise=0.07, rng=None):
    """
    生成双月牙非凸流形数据 (K=2, d=2)。
    通过 rng 派生整数种子调用 sklearn.datasets.make_moons，保证严格可复现。
    """
    rng = np.random.default_rng() if rng is None else rng
    seed = int(rng.integers(0, 2**31 - 1))
    X, y = make_moons(n_samples=N, noise=noise, shuffle=True, random_state=seed)
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int)


def make_concentric_circles(N, factor=0.45, noise=0.05, rng=None):
    """
    生成同心圆环非凸流形数据 (K=2, d=2)。
    factor 为内环与外环半径比，noise 为径向高斯噪声标准差。
    """
    rng = np.random.default_rng() if rng is None else rng
    seed = int(rng.integers(0, 2**31 - 1))
    X, y = make_circles(n_samples=N, factor=factor, noise=noise,
                        shuffle=True, random_state=seed)
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int)


# ---------------------------------------------------------------------------
# 2. 分布式切分
# ---------------------------------------------------------------------------
@dataclass
class DistributedData:
    X_list: list            # 第 i 个元素: (n_i, d)
    y_list: list            # 第 i 个元素: (n_i,)
    idx_list: list          # 第 i 个元素: (n_i,) 在全局 X 中的下标
    mode: str = ""
    info: dict = field(default_factory=dict)

    @property
    def m(self):
        return len(self.X_list)

    @property
    def sizes(self):
        return np.array([len(ix) for ix in self.idx_list])

    @property
    def y_global_order(self):
        """与“按机器顺序纵向拼接”一致的真实标签 (N,)"""
        return np.concatenate(self.y_list)

    @property
    def X_global_order(self):
        return np.vstack(self.X_list)


def _sizes_from_proportions(N, props, min_size):
    """把比例变成整数样本数，总和 = N，且每台 >= min_size。"""
    m = len(props)
    assert N >= m * min_size, "样本太少，无法保证每台机器的最小样本数"
    extra = N - m * min_size
    raw = np.asarray(props, dtype=float) / np.sum(props) * extra
    sizes = np.floor(raw).astype(int)
    # 最大余数法补齐
    rem = extra - sizes.sum()
    order = np.argsort(-(raw - sizes))
    sizes[order[:rem]] += 1
    return sizes + min_size


def split_data(X, y, m, mode="balanced", rng=None, imbalance_ratio=4.0,
               dirichlet_alpha=0.3, min_size=5):
    """
    把全局数据切到 m 台机器上。

    mode
    ----
    'balanced'         : 均衡切分，随机打乱后每台约 N/m 个。
    'size_imbalanced'  : 节点样本量不均，样本量按 1 : ... : imbalance_ratio 线性递增。
    'label_skew'       : 簇分布不均（非独立同分布），每个簇按 Dirichlet(alpha) 分给各机器，
                         alpha 越小越偏斜。保证每台机器至少 min_size 个样本。
    """
    rng = np.random.default_rng() if rng is None else rng
    N = len(y)
    K = int(y.max()) + 1

    if mode in ("balanced", "size_imbalanced"):
        if mode == "balanced":
            props = np.ones(m)
        else:
            props = np.linspace(1.0, imbalance_ratio, m)
        sizes = _sizes_from_proportions(N, props, min_size)
        perm = rng.permutation(N)
        bounds = np.concatenate([[0], np.cumsum(sizes)])
        idx_list = [np.sort(perm[bounds[i]:bounds[i + 1]]) for i in range(m)]
        info = {"props": props}

    elif mode == "label_skew":
        for _ in range(1000):
            buckets = [[] for _ in range(m)]
            for k in range(K):
                idx_k = rng.permutation(np.where(y == k)[0])
                p = rng.dirichlet(dirichlet_alpha * np.ones(m))
                cuts = (np.cumsum(p)[:-1] * len(idx_k)).astype(int)
                for i, part in enumerate(np.split(idx_k, cuts)):
                    buckets[i].extend(part.tolist())
            if min(len(b) for b in buckets) >= min_size:
                break
        else:
            raise RuntimeError("label_skew 1000 次都没满足 min_size，请调大 alpha 或调小 min_size")
        idx_list = [np.sort(np.asarray(b, dtype=int)) for b in buckets]
        info = {"dirichlet_alpha": dirichlet_alpha}
    else:
        raise ValueError(f"未知切分模式: {mode}")

    # 自检：不重不漏
    all_idx = np.concatenate(idx_list)
    assert len(all_idx) == N and len(np.unique(all_idx)) == N, "切分出现重复或遗漏"

    return DistributedData(
        X_list=[X[ix] for ix in idx_list],
        y_list=[y[ix] for ix in idx_list],
        idx_list=idx_list, mode=mode, info=info,
    )


# ---------------------------------------------------------------------------
# 3. 公共锚点采样
# ---------------------------------------------------------------------------
def _pick_anchor_indices(y, a, mode="random", missing_cluster=0, rng=None):
    """按指定模式从标签数组 y 中无放回抽取 a 个下标。"""
    rng = np.random.default_rng() if rng is None else rng
    if mode == "random":
        cand = np.arange(len(y))
        if a > len(cand):
            raise ValueError(f"候选池只有 {len(cand)} 个点，抽不出 a={a} 个锚点")
        return rng.choice(cand, size=a, replace=False)

    if mode == "missing_cluster":
        cand = np.where(y != missing_cluster)[0]
        if a > len(cand):
            raise ValueError(f"排除簇 {missing_cluster} 后只有 {len(cand)} 个点，抽不出 a={a} 个锚点")
        return rng.choice(cand, size=a, replace=False)

    if mode == "stratified":
        classes = np.unique(y)
        C = len(classes)
        counts = np.full(C, a // C)
        if a % C > 0:
            extra_cls = rng.choice(C, size=a % C, replace=False)
            counts[extra_cls] += 1
        picks = []
        for cls, cnt in zip(classes, counts):
            if cnt == 0:
                continue
            cand = np.where(y == cls)[0]
            if cnt > len(cand):
                raise ValueError(f"簇 {cls} 只有 {len(cand)} 个点，分层抽不出 {cnt} 个锚点")
            picks.append(rng.choice(cand, size=cnt, replace=False))
        return rng.permutation(np.concatenate(picks))

    raise ValueError(f"未知锚点模式: {mode}")


def sample_anchors(X_pool, y_pool, a, mode="random", missing_cluster=0, rng=None):
    """
    从“公共样本池”中抽 a 个锚点 A (a, d)。

    公共样本池与各机器的私有数据相互独立（例如同分布的公开数据），
    这样锚点不会和私有点重复，也不需要任何机器泄露原始数据。

    mode
    ----
    'stratified'      : 按簇分层均匀抽样（干净全覆盖基准，避免小 a 时意外漏簇）。
    'random'          : 无标签均匀随机抽样（真实无监督场景）。
    'missing_cluster' : 故意把第 missing_cluster 个簇整个排除后再抽（漏簇压力测试）。

    返回
    ----
    A : (a, d)
    y_A : (a,)  锚点的真实簇标签（只用于分析，算法本身不使用）
    """
    pick = _pick_anchor_indices(y_pool, a, mode=mode,
                                missing_cluster=missing_cluster, rng=rng)
    return X_pool[pick], y_pool[pick]


def extract_anchors_from_private(dd, a, mode="random", missing_cluster=0,
                                 rng=None, min_keep=2):
    """
    可选模式（兼容真实数据集）：从各节点私有数据中抽 a 个点作为公共锚点。

    被抽中的点会从所属节点的私有集合中【移除】，变成公共锚点：
    - 避免同一个点在 X_tilde = [X_i; A] 中出现两次；
    - 评估时只在剩余私有样本上算 ARI/NMI/重建误差，不重复计入锚点。
    注意：这些点的原始坐标相当于被公开了（真实应用中应是可公开的样本）。

    返回
    ----
    dd_new : DistributedData（已去掉锚点）
    A : (a, d),  y_A : (a,)
    """
    node_of = np.concatenate([np.full(len(ix), i) for i, ix in enumerate(dd.idx_list)])
    pos_of = np.concatenate([np.arange(len(ix)) for ix in dd.idx_list])
    y_all = dd.y_global_order
    pick = _pick_anchor_indices(y_all, a, mode=mode,
                                missing_cluster=missing_cluster, rng=rng)
    A = np.vstack(dd.X_list)[pick]
    y_A = y_all[pick]

    keep_masks = [np.ones(len(ix), dtype=bool) for ix in dd.idx_list]
    for p in pick:
        keep_masks[node_of[p]][pos_of[p]] = False
    for i, km in enumerate(keep_masks):
        if km.sum() < min_keep:
            raise RuntimeError(f"节点 {i} 被抽走锚点后只剩 {km.sum()} 个私有点")
    dd_new = DistributedData(
        X_list=[Xi[km] for Xi, km in zip(dd.X_list, keep_masks)],
        y_list=[yi[km] for yi, km in zip(dd.y_list, keep_masks)],
        idx_list=[ix[km] for ix, km in zip(dd.idx_list, keep_masks)],
        mode=dd.mode, info={**dd.info, "anchor_source": "private"},
    )
    return dd_new, A, y_A
