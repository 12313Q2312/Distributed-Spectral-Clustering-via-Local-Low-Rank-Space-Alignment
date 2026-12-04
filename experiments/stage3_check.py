"""
阶段 3 自检：本文方法第 0~3 步 + Procrustes 消融 + 与同等锚点 Nyström 对比。
运行：python -m experiments.stage3_check

说明：本阶段 ARI 所用的谱聚类是阶段 2 已对拍过的共享对偶分解 topk_factor（临时代用），
第 4 步的正式版本 A / B 及体检在阶段 4 实现。
"""
import warnings

import numpy as np

from src.data import make_gaussian_blobs, split_data, sample_anchors
from src.kernels import estimate_global_sigma
from src.metrics import clustering_scores, kernel_block_errors, aggregate_runs, format_mean_std
from src.baselines import nystrom_sc
from src.proposed import proposed_fit, procrustes_align, anchor_residuals
from src.spectral import topk_factor, rownorm_kmeans

SEED = 2026
N, K, d, m, a, r = 180, 3, 2, 2, 6, 3
REPEATS = 10


def make_case(rep, anchor_mode, sigma_scale):
    rng = np.random.default_rng(SEED + rep)
    X, y, centers = make_gaussian_blobs(N, K, d=d, rng=rng)
    Xp, yp, _ = make_gaussian_blobs(300, K, d=d, centers=centers, rng=rng)
    dd = split_data(X, y, m, mode="balanced", rng=rng)
    A, yA = sample_anchors(Xp, yp, a, mode=anchor_mode, missing_cluster=0, rng=rng)
    sigma, _ = estimate_global_sigma(dd.X_list, sigma_scale=sigma_scale, rng=rng)
    return dd, A, yA, sigma


def cluster_from_factor(Phi, seed):
    U, _, _ = topk_factor(Phi, K)
    return rownorm_kmeans(U, K, seed)


def unit_test_procrustes():
    print("=" * 72, "\n【0】Procrustes 单元测试：人为旋转后能否精确找回")
    rng = np.random.default_rng(0)
    PA_ref = rng.standard_normal((a, r))
    Q_true, _ = np.linalg.qr(rng.standard_normal((r, r)))
    PA_i = PA_ref @ Q_true.T                              # 节点 i 的坐标 = 参考坐标被转了一下
    PX_i = rng.standard_normal((5, r))
    _, aA, Qs, Gs = procrustes_align([PX_i, PX_i], [PA_i, PA_ref], ref_idx=1)
    print(f"||Q_估计 - Q_真|| = {np.linalg.norm(Qs[0] - Q_true):.2e}, "
          f"||Q^T Q - I|| = {np.linalg.norm(Qs[0].T @ Qs[0] - np.eye(r)):.2e}, "
          f"对齐后锚点残差 = {anchor_residuals(aA, 1)[0]:.2e}, Gamma = {Gs[0]}")


def detail_case(anchor_mode, sigma_scale, rep=0):
    dd, A, yA, sigma = make_case(rep, anchor_mode, sigma_scale)
    print("-" * 72)
    print(f"场景: 锚点={anchor_mode}, σ×{sigma_scale} (σ={sigma:.3f}), 第 {rep} 次, "
          f"节点样本数 {dd.sizes.tolist()}, 锚点簇分布 {np.bincount(yA, minlength=K).tolist()}")
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        on = proposed_fit(dd, A, sigma, r, use_procrustes=True)
        off = proposed_fit(dd, A, sigma, r, use_procrustes=False)
    for w in {str(w.message) for w in wl}:
        print("  [警告]", w)
    for i, v in enumerate(on["local_vals"]):
        print(f"  节点{i} 本地前 r 个特征值: {v}")
    ref = on["ref_idx"]
    for i, G in enumerate(on["Gamma_list"]):
        if G is None:
            continue
        print(f"  节点{i}→参考节点{ref}: Gamma = {G}, Gamma.min = {G.min():.4e}, "
              f"min/max = {G.min() / G.max():.3e}")
        print(f"  Q_{i} =\n{np.array2string(on['Q_list'][i], prefix='    ')}")
    print(f"  锚点残差  对齐前 {anchor_residuals(on['raw_A_list'], ref)[0]:.4f} → "
          f"对齐后 {anchor_residuals(on['aligned_A_list'], ref)[0]:.4f}")
    e_off = kernel_block_errors(dd.X_list, off["aligned_X_list"], sigma)
    e_on = kernel_block_errors(dd.X_list, on["aligned_X_list"], sigma)
    print(f"  跨节点误差 无对齐 {e_off['cross']:.4f} → 有对齐 {e_on['cross']:.4f}  "
          f"(节点内误差 {e_on['within']:.4f}，对齐不影响它)")


def benchmark(anchor_mode, sigma_scale):
    rows = {}
    for rep in range(REPEATS):
        dd, A, yA, sigma = make_case(rep, anchor_mode, sigma_scale)
        yt = dd.y_global_order
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            outs = {
                "本文(对齐,r=3)": proposed_fit(dd, A, sigma, r, use_procrustes=True),
                "本文(无对齐,r=3)": proposed_fit(dd, A, sigma, r, use_procrustes=False),
            }
            nys = {
                "Nyström(l=6)": nystrom_sc(dd, K, sigma, A, seed=rep),
                "Nyström(秩3)": nystrom_sc(dd, K, sigma, A, rank=r, seed=rep),
            }
        n_gamma_warn = sum("Gamma" in str(w.message) for w in wl)
        for name, out in outs.items():
            rec = clustering_scores(yt, cluster_from_factor(out["Phi_hat"], rep))
            e = kernel_block_errors(dd.X_list, out["aligned_X_list"], sigma)
            G = [g for g in out["Gamma_list"] if g is not None][0]
            c = out["cost"].as_dict()
            rec.update({"跨节点误差": e["cross"], "节点内误差": e["within"],
                        "Gmin": G.min(), "Gratio": G.min() / G.max(),
                        "锚点残差": anchor_residuals(out["aligned_A_list"], out["ref_idx"])[0],
                        "对数": c["kernel_pairs"], "通信": c["comm_floats"]})
            rows.setdefault(name, []).append(rec)
        for name, out in nys.items():
            rec = clustering_scores(yt, out["labels"])
            e = kernel_block_errors(dd.X_list, out["Phi_list"], sigma)
            c = out["cost"].as_dict()
            rec.update({"跨节点误差": e["cross"], "节点内误差": e["within"],
                        "Gmin": np.nan, "Gratio": np.nan, "锚点残差": np.nan,
                        "对数": c["kernel_pairs"], "通信": c["comm_floats"]})
            rows.setdefault(name, []).append(rec)
        rows.setdefault("_warn", []).append(n_gamma_warn)

    print(f"\n锚点={anchor_mode}, σ×{sigma_scale}, 重复 {REPEATS} 次；"
          f"Gamma 健康警告共 {sum(rows.pop('_warn'))} 次")
    hdr = ["ARI", "NMI", "跨节点误差", "节点内误差", "Gamma.min", "min/max", "锚点残差"]
    print(f"{'方法':<18}" + "".join(f"{h:>16}" for h in hdr) + f"{'对数':>8}{'通信':>7}")
    for name, recs in rows.items():
        g = aggregate_runs(recs)
        cells = [g["ARI"], g["NMI"], g["跨节点误差"], g["节点内误差"], g["Gmin"], g["Gratio"], g["锚点残差"]]
        print(f"{name:<16}" + "".join(f"{format_mean_std(c, 3):>17}" for c in cells)
              + f"{g['对数'][0]:>9.0f}{g['通信'][0]:>7.0f}")


def main():
    np.set_printoptions(precision=4, suppress=True)
    warnings.filterwarnings("ignore", message="a=")        # a=6=2r 时不会触发，这里只是保险
    unit_test_procrustes()
    print("=" * 72, "\n【1】单次详细解剖")
    detail_case("random", 1.0)
    detail_case("missing_cluster", 0.5)
    print("=" * 72, "\n【2】标杆设置 N=180, K=3, m=2, a=6, r=3 的 10 次重复对比")
    for scale in (1.0, 0.5):
        for mode in ("random", "missing_cluster"):
            benchmark(mode, scale)
    print("=" * 72, "\n阶段 3 自检完成")


if __name__ == "__main__":
    main()
