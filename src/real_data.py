"""
阶段 6 真实公开数据集加载、独立锚点留出、无标签特征分布偏移划分与零泄露分布式精确标准化。

支持数据集：
  - Wine          : N0=178,  d=13,  K=3   (表格型，采用分布式精确 Z-score 标准化)
  - Breast Cancer : N0=569,  d=30,  K=2   (表格型，采用分布式精确 Z-score 标准化)
  - Digits        : N0=1797, d=64,  K=10  (图像型，采用固定像素域 [0, 16] -> [0, 1] 缩放)
  - USPS          : N0=9298, d=256, K=10  (图像型，采用固定像素域 [-1, 1] -> [0, 1] 缩放)
"""
import bz2
from dataclasses import dataclass
import io
from pathlib import Path
import shutil
import subprocess
import urllib.request

import numpy as np
from sklearn.datasets import (fetch_openml, load_breast_cancer, load_digits,
                              load_svmlight_file, load_wine)

from .data import DistributedData, _sizes_from_proportions, split_data


@dataclass
class RealDatasetSpec:
    key: str
    title: str
    X: np.ndarray           # (N0, d) float64 原始特征
    y: np.ndarray           # (N0,)   int64   0..K-1 连续簇标签
    K: int
    prep_mode: str          # 'distributed_zscore' 或 'pixel_0_1'
    pixel_bounds: tuple = (0.0, 1.0)


# ---------------------------------------------------------------------------
# 1. 零泄露分布式精确 Z-score 标准化
# ---------------------------------------------------------------------------
def distributed_zscore_standardize(X_list, A):
    """
    分布式精确全局 Z-score 标准化（严禁上传原始样本，也无需额外公共样本）。

    通信协议：
      1. 各节点 i 仅在本地计算并上传充分统计量 (n_i, sum_x_i, sum_x2_i)，
         每节点仅上传 (2d + 1) 个标量；
      2. 服务器精确汇总全局均值 mu 与全局标准差 std（与集中式 StandardScaler 严格等价，ddof=0），
         对零方差常数特征维按 StandardScaler 惯例置 scale=1.0；
      3. 服务器将 (mu, scale) 广播给各节点，同时用同一 (mu, scale) 标准化公共锚点集 A。

    返回
    ----
    X_list_std : list of (n_i, d)
    A_std      : (a, d)
    info       : dict，含 mean, scale, upload_scalars, broadcast_scalars
    """
    if len(X_list) == 0:
        raise ValueError("X_list 不能为空")
    d = X_list[0].shape[1]
    m = len(X_list)

    # 第 1 步：各节点本地统计充分统计量
    n_total = 0
    sum_x_total = np.zeros(d, dtype=np.float64)
    sum_x2_total = np.zeros(d, dtype=np.float64)

    for Xi in X_list:
        Xi64 = np.asarray(Xi, dtype=np.float64)
        n_i = int(len(Xi64))
        sum_x_i = np.sum(Xi64, axis=0, dtype=np.float64)
        sum_x2_i = np.sum(np.square(Xi64), axis=0, dtype=np.float64)
        n_total += n_i
        sum_x_total += sum_x_i
        sum_x2_total += sum_x2_i

    if n_total < 2:
        raise ValueError("全局私有样本总数不足 2，无法计算标准差")

    # 第 2 步：服务器精确聚合全局均值与标准差
    global_mean = sum_x_total / float(n_total)
    global_var = np.maximum(sum_x2_total / float(n_total) - np.square(global_mean), 0.0)
    global_std = np.sqrt(global_var)
    scale = np.where(global_std > 0.0, global_std, 1.0)

    # 第 3 步：各节点本地标准化 + 公共锚点同尺度标准化
    X_list_std = [(np.asarray(Xi, dtype=np.float64) - global_mean) / scale for Xi in X_list]
    A_std = (np.asarray(A, dtype=np.float64) - global_mean) / scale

    info = {
        "mean": global_mean,
        "scale": scale,
        "upload_scalars": int(m * (2 * d + 1)),
        "broadcast_scalars": int(m * 2 * d),
    }
    return X_list_std, A_std, info


def fixed_pixel_scale(X_list, A, low, high):
    """按传感器已知固定物理量程 [low, high] 线性缩放到 [0, 1]，零统计量通信。"""
    span = float(high - low)
    if span <= 0:
        raise ValueError(f"非法像素量程 [{low}, {high}]")
    X_list_scaled = [np.clip((np.asarray(Xi, dtype=np.float64) - low) / span, 0.0, 1.0)
                     for Xi in X_list]
    A_scaled = np.clip((np.asarray(A, dtype=np.float64) - low) / span, 0.0, 1.0)
    return X_list_scaled, A_scaled, {"upload_scalars": 0, "broadcast_scalars": 0}


# ---------------------------------------------------------------------------
# 2. 无真实标签参与的特征分布偏移划分 (Feature Shift)
# ---------------------------------------------------------------------------
def split_feature_shift(X, y, m, rng=None, noise_std=0.35, min_size=5):
    """
    严格无监督特征分布偏移划分（全程绝不读取真实标签 y）：
      1. 对特征矩阵 X 做零均值单位方差临时缩放后，提取第 1 主成分方向 v1（最大方差投影轴）；
      2. 计算每个样本的一维主特征得分 z_p，叠加适度高斯扰动 noise_std 形成连续偏移重叠带；
      3. 按得分排序切分为 m 个容量均衡的节点分片。
    """
    rng = np.random.default_rng() if rng is None else rng
    X64 = np.asarray(X, dtype=np.float64)
    N = len(X64)

    mu = X64.mean(axis=0)
    sd = X64.std(axis=0)
    Xn = (X64 - mu) / np.where(sd > 0.0, sd, 1.0)

    # 仅取第一右奇异向量（无需完整 N×N SVD）
    _, _, Vt = np.linalg.svd(Xn, full_matrices=False)
    pc1 = Xn @ Vt[0]
    # 固定主轴符号约定（使最大绝对值分量为正，消除不同平台 SVD 符号随机性）
    if pc1[np.argmax(np.abs(pc1))] < 0:
        pc1 = -pc1
    pc1_std = float(pc1.std())
    z = (pc1 - pc1.mean()) / (pc1_std if pc1_std > 1e-12 else 1.0)
    score = z + noise_std * rng.standard_normal(N)

    order = np.argsort(score)
    sizes = _sizes_from_proportions(N, np.ones(m), min_size=min_size)
    bounds = np.concatenate([[0], np.cumsum(sizes)])
    idx_list = [np.sort(order[bounds[i]:bounds[i + 1]]) for i in range(m)]

    all_idx = np.concatenate(idx_list)
    assert len(all_idx) == N and len(np.unique(all_idx)) == N, "feature_shift 切分出现重复或遗漏"

    return DistributedData(
        X_list=[X64[ix] for ix in idx_list],
        y_list=[y[ix] for ix in idx_list],
        idx_list=idx_list,
        mode="feature_shift",
        info={"noise_std": noise_std},
    )


# ---------------------------------------------------------------------------
# 3. 四大公开数据集加载与分布式实验用例准备
# ---------------------------------------------------------------------------
def _download_and_pack_usps(cache_dir: Path, npz_path: Path):
    """
    跨平台零额外依赖自动下载并缓存 USPS 数据集 (N0=9298, d=256, K=10)：
      1. 优先从台湾大学 LIBSVM 官方源下载 usps.bz2 (7291 训练样本) + usps.t.bz2 (2007 测试样本)，
         若 Python 3.13+/3.14 因严格 X509 SKI 扩展拦截旧证书，则调用系统原生 curl 执行标准验证下载；
      2. 若 LIBSVM 源不可达，自动回退至 scikit-learn fetch_openml('usps', version=2, parser='auto')。
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    base_url = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass"
    files = ("usps.bz2", "usps.t.bz2")

    try:
        Xs, ys = [], []
        for fname in files:
            dest = cache_dir / fname
            if not dest.exists() or dest.stat().st_size < 100_000:
                url = f"{base_url}/{fname}"
                print(f"[USPS] Downloading {url} ...")
                try:
                    with urllib.request.urlopen(url, timeout=45) as resp:
                        dest.write_bytes(resp.read())
                except Exception:
                    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
                    if not curl_bin:
                        raise
                    subprocess.run(
                        [curl_bin, "-fSL", "--connect-timeout", "20", "--retry", "2", url, "-o", str(dest)],
                        check=True,
                    )
            raw_bytes = bz2.decompress(dest.read_bytes())
            Xi, yi = load_svmlight_file(io.BytesIO(raw_bytes), n_features=256)
            Xs.append(Xi.toarray().astype(np.float64))
            ys.append(yi.astype(np.int64))

        X = np.vstack(Xs)
        _, y = np.unique(np.concatenate(ys), return_inverse=True)
        y = y.astype(np.int64)
        np.savez_compressed(npz_path, X=X, y=y)
        return X, y
    except Exception as exc:
        print(f"[USPS] LIBSVM mirror unavailable ({exc}); falling back to OpenML ...")
        ds = fetch_openml("usps", version=2, as_frame=False, parser="auto",
                          data_home=str(cache_dir / "openml_raw"))
        X = np.asarray(ds.data, dtype=np.float64)
        _, y = np.unique(ds.target, return_inverse=True)
        y = y.astype(np.int64)
        np.savez_compressed(npz_path, X=X, y=y)
        return X, y


def load_real_dataset(name, cache_dir=None):
    """加载指定公开数据集并统一整理标签为 0..K-1。"""
    key = name.lower()
    if cache_dir is None:
        cache_dir = Path(__file__).resolve().parent.parent / "data_cache"
    else:
        cache_dir = Path(cache_dir)

    if key == "wine":
        ds = load_wine()
        X = np.asarray(ds.data, dtype=np.float64)
        _, y = np.unique(ds.target, return_inverse=True)
        return RealDatasetSpec("wine", "Wine", X, y, 3, "distributed_zscore")

    if key in ("breast_cancer", "wdbc"):
        ds = load_breast_cancer()
        X = np.asarray(ds.data, dtype=np.float64)
        _, y = np.unique(ds.target, return_inverse=True)
        return RealDatasetSpec("breast_cancer", "Breast Cancer", X, y, 2, "distributed_zscore")

    if key == "digits":
        ds = load_digits()
        X = np.asarray(ds.data, dtype=np.float64)
        _, y = np.unique(ds.target, return_inverse=True)
        return RealDatasetSpec("digits", "Digits", X, y, 10, "pixel_0_1", (0.0, 16.0))

    if key == "usps":
        npz_path = cache_dir / "usps.npz"
        if npz_path.exists():
            raw = np.load(npz_path)
            X = np.asarray(raw["X"], dtype=np.float64)
            y = np.asarray(raw["y"], dtype=np.int64)
        else:
            X, y = _download_and_pack_usps(cache_dir, npz_path)

        lo = -1.0 if X.min() < -0.05 else 0.0
        hi = 255.0 if X.max() > 16.5 else (2.0 if X.max() > 1.5 else 1.0)
        return RealDatasetSpec("usps", "USPS", X, y, 10, "pixel_0_1", (lo, hi))

    raise ValueError(f"未知真实数据集名称: {name}")


def prepare_real_distributed_case(spec: RealDatasetSpec, m=5, a=None,
                                  partition="random", seed=0):
    """
    按严格无重叠协议构造单次分布式实验用例：
      1. 在划分私有节点前，从 N0 个原始样本中无放回均匀随机留出 a = 2K 个公共锚点，
         并从私有评估集 (N = N0 - a) 中彻底剔除；
      2. 将剩余 N 个私有样本按 'random'（均衡随机）或 'feature_shift'（无标签特征偏移）划入 m 台节点；
      3. 执行分布式精确 Z-score（表格数据）或固定像素范围缩放（图像数据），返回标准化后的 DistributedData 与锚点 A。
    """
    K = spec.K
    if a is None:
        a = 2 * K
    rng = np.random.default_rng(seed)
    N0 = len(spec.y)
    if a >= N0 - m * K:
        raise ValueError(f"锚点数 a={a} 过大，剩余私有样本不足")

    # 1. 独立留出公共锚点并从私有评估集中剔除
    anchor_orig_idx = np.sort(rng.choice(N0, size=a, replace=False))
    priv_mask = np.ones(N0, dtype=bool)
    priv_mask[anchor_orig_idx] = False
    priv_orig_idx = np.nonzero(priv_mask)[0]

    A_raw = spec.X[anchor_orig_idx]
    y_A = spec.y[anchor_orig_idx]
    X_priv_raw = spec.X[priv_orig_idx]
    y_priv = spec.y[priv_orig_idx]

    # 2. 划分 m 台节点的私有样本
    if partition == "random":
        dd_raw = split_data(X_priv_raw, y_priv, m=m, mode="balanced",
                            min_size=max(5, K), rng=rng)
    elif partition == "feature_shift":
        dd_raw = split_feature_shift(X_priv_raw, y_priv, m=m, rng=rng,
                                     min_size=max(5, K))
    else:
        raise ValueError(f"未知划分模式: {partition}")

    # 3. 零泄露标准化 / 像素缩放
    if spec.prep_mode == "distributed_zscore":
        X_list_std, A_std, prep_info = distributed_zscore_standardize(dd_raw.X_list, A_raw)
    elif spec.prep_mode == "pixel_0_1":
        lo, hi = spec.pixel_bounds
        X_list_std, A_std, prep_info = fixed_pixel_scale(dd_raw.X_list, A_raw, lo, hi)
    else:
        raise ValueError(f"未知预处理模式: {spec.prep_mode}")

    # 将节点局部下标映射回原数据集全局下标，便于零重叠审计单测
    orig_node_idx_list = [priv_orig_idx[ix] for ix in dd_raw.idx_list]

    dd_std = DistributedData(
        X_list=X_list_std,
        y_list=dd_raw.y_list,
        idx_list=dd_raw.idx_list,
        mode=partition,
        info={
            "dataset": spec.key,
            "prep_mode": spec.prep_mode,
            "anchor_orig_idx": anchor_orig_idx,
            "priv_orig_idx_list": orig_node_idx_list,
            "prep_upload_scalars": prep_info["upload_scalars"],
        },
    )
    return dd_std, A_std, y_A, prep_info
