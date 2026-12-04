"""
阶段 6（正式合流与修补版）：四大真实公开数据集统一分布式谱聚类验证。

核心特性：
  1. 100% 复用主工程 src/ 下的核函数 (kernels.py)、局部低秩对齐与对偶求解器 (proposed.py)、
     对照基线 (baselines.py) 与匈牙利匹配 ACC/ARI/NMI 评测 (metrics.py)。
  2. 修复表格数据标准化暗坑：Wine 与 Breast Cancer 采用零泄露分布式精确 Z-score
     (distributed_zscore_standardize，每节点仅上传 2d+1 个充分统计量标量，与集中式 StandardScaler 误差 < 1e-12)；
     Digits 与 USPS 采用固定物理像素范围缩放到 [0, 1]。
  3. 严格控制实验：m=5, r=K, a=2K（划分前独立留出并从私有评估集剔除，零交集），种子 0..9 重复 10 次；
     覆盖 4 类场景：(random, s=1.0)、(random, s=0.5)、(feature_shift, s=1.0)、(feature_shift, s=0.5)。
  4. 自动健康监控：记录 LLSA 版本 B 的 lam_max 与最小奇异值比；若任意种子触发 lam_max > 1.01 或 d_min <= 0，
     自动补跑并汇报版本 A (clip_zero=True) 对照。
  5. USPS 主实验额外追加高预算 DML (c=50/节点 总250点、c=80/节点 总400点) 精度-通信权衡对照。

运行：
  - 仅跑 4 项单元测试：python -u -m experiments.stage6_real_datasets --only-tests
  - 跑全量阶段 6 实验：python -u -m experiments.stage6_real_datasets
产物：
  - results/stage6_real_datasets_refined.csv
  - results/stage6_real_datasets_refined.md
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import csv
import itertools
from pathlib import Path
import time
import warnings

import numpy as np
from sklearn.preprocessing import StandardScaler

from src.baselines import centralized_sc, dml_sc, nystrom_sc
from src.kernels import estimate_global_sigma
from src.metrics import (aggregate_runs, clustering_accuracy,
                         clustering_scores, format_mean_std)
from src.proposed import (proposed_fit, proposed_sc, server_sc_dual,
                          server_sc_explicit)
from src.real_data import (distributed_zscore_standardize, load_real_dataset,
                           prepare_real_distributed_case, split_feature_shift)

M_NODES = 5
SEEDS = list(range(10))
DATASETS_ALL = ["wine", "breast_cancer", "digits", "usps"]
SCENARIOS = [
    ("random", 1.0, "主实验: 均衡随机 + 标准核宽 (s=1.0)"),
    ("random", 0.5, "压力 1: 均衡随机 + 半核宽 (s=0.5)"),
    ("feature_shift", 1.0, "压力 2: 特征偏移 + 标准核宽 (s=1.0)"),
    ("feature_shift", 0.5, "压力 3: 特征偏移 + 半核宽 (s=0.5)"),
]


# ---------------------------------------------------------------------------
# 1. 四项强制验收单元测试
# ---------------------------------------------------------------------------
def _subspace_distance(U1, U2):
    Q1, _ = np.linalg.qr(U1)
    Q2, _ = np.linalg.qr(U2)
    return float(np.linalg.norm(Q1 @ Q1.T - Q2 @ Q2.T, ord=2))


def run_acceptance_unit_tests(include_usps=True):
    print("=" * 100)
    print("【阶段 6 前置验收】开始执行 4 项严格单元测试...")

    # ① ACC 置换不变性与精确度校验
    rng = np.random.default_rng(42)
    y_true3 = np.repeat([0, 1, 2], 30)
    y_pred3 = y_true3.copy()
    y_pred3[:9] = (y_pred3[:9] + 1) % 3  # 精确错分 9/90 = 10%，理论 ACC = 0.90
    base_acc = clustering_accuracy(y_true3, y_pred3)
    assert np.isclose(base_acc, 0.90, atol=1e-15), f"ACC 基准计算错误: {base_acc}"
    for perm in itertools.permutations([0, 1, 2]):
        mapped = np.asarray(perm)[y_pred3]
        assert abs(clustering_accuracy(y_true3, mapped) - base_acc) == 0.0

    y_true10 = rng.integers(0, 10, size=500)
    y_pred10 = rng.integers(0, 10, size=500)
    acc10_ref = clustering_accuracy(y_true10, y_pred10)
    for _ in range(20):
        perm10 = rng.permutation(10) * 7 + 13  # 非连续任意双射标签编号
        assert abs(clustering_accuracy(y_true10, perm10[y_pred10]) - acc10_ref) == 0.0
    print("  [通过] 单测 ①：ACC 匈牙利匹配准确率满足严格标签置换不变性 (误差 = 0.0)")

    # ② 公共锚点与私有评估集零交集 + feature_shift 零标签泄露校验
    check_names = ["wine", "breast_cancer", "digits"] + (["usps"] if include_usps else [])
    for dname in check_names:
        spec = load_real_dataset(dname)
        N0, a = len(spec.y), 2 * spec.K
        for part in ("random", "feature_shift"):
            dd, A, yA, _ = prepare_real_distributed_case(spec, m=M_NODES, a=a, partition=part, seed=0)
            a_idx = dd.info["anchor_orig_idx"]
            p_idx = np.concatenate(dd.info["priv_orig_idx_list"])
            assert len(a_idx) == a and len(p_idx) == N0 - a
            assert len(np.intersect1d(a_idx, p_idx)) == 0, f"{dname} 锚点与私有评估集存在重叠!"
            assert len(np.unique(np.concatenate([a_idx, p_idx]))) == N0

    # 验证 feature_shift 完全不依赖标签 y
    spec_bc = load_real_dataset("breast_cancer")
    dd_f1 = split_feature_shift(spec_bc.X, spec_bc.y, m=M_NODES, rng=np.random.default_rng(7))
    fake_y = np.zeros_like(spec_bc.y)
    dd_f2 = split_feature_shift(spec_bc.X, fake_y, m=M_NODES, rng=np.random.default_rng(7))
    for ix1, ix2 in zip(dd_f1.idx_list, dd_f2.idx_list):
        assert np.array_equal(ix1, ix2), "feature_shift 切分读取了真实标签 y!"
    print(f"  [通过] 单测 ②：全部数据集锚点与私有评估集严格零交集，且 feature_shift 零标签参与")

    # ③ distributed_zscore_standardize 与集中式 StandardScaler 误差 < 1e-12
    max_z_err = 0.0
    for dname in ("wine", "breast_cancer"):
        spec = load_real_dataset(dname)
        rng_z = np.random.default_rng(123)
        a = 2 * spec.K
        a_ix = rng_z.choice(len(spec.y), size=a, replace=False)
        p_mask = np.ones(len(spec.y), dtype=bool)
        p_mask[a_ix] = False
        A_raw = spec.X[a_ix]
        X_priv = spec.X[p_mask]
        # 故意构造不均衡切分验证加权充分统计量聚合
        cuts = np.linspace(0, len(X_priv), M_NODES + 1, dtype=int)
        X_shards = [X_priv[cuts[i]:cuts[i + 1]] for i in range(M_NODES)]

        X_dist_list, A_dist, _ = distributed_zscore_standardize(X_shards, A_raw)
        scaler = StandardScaler().fit(np.vstack(X_shards))
        X_cent = scaler.transform(np.vstack(X_shards))
        A_cent = scaler.transform(A_raw)

        err_x = float(np.max(np.abs(np.vstack(X_dist_list) - X_cent)))
        err_a = float(np.max(np.abs(A_dist - A_cent)))
        max_z_err = max(max_z_err, err_x, err_a)
        assert err_x < 1e-12 and err_a < 1e-12, f"{dname} Z-score 误差超限: {err_x}, {err_a}"
    print(f"  [通过] 单测 ③：distributed_zscore_standardize 与集中式 StandardScaler 最大绝对误差 = {max_z_err:.3e} (< 1e-12)")

    # ④ 真实数据上版本 A (clip_zero=False) 与版本 B 对拍误差 < 1e-12
    max_eig_err, max_sub_err = 0.0, 0.0
    for dname in ("wine", "breast_cancer"):
        spec = load_real_dataset(dname)
        dd, A, _, _ = prepare_real_distributed_case(spec, m=M_NODES, a=2 * spec.K, partition="random", seed=0)
        sigma, _ = estimate_global_sigma(dd.X_list, sigma_scale=1.0, weighted=True, rng=np.random.default_rng(0))
        fit = proposed_fit(dd, A, sigma, r=spec.K, use_procrustes=True)
        out_A = server_sc_explicit(fit["Phi_hat"], spec.K, clip_zero=False, seed=0)
        out_B = server_sc_dual(fit["Phi_hat"], spec.K, seed=0)
        eig_err = float(np.max(np.abs(out_A["eigvals"] - out_B["eigvals"])))
        sub_err = _subspace_distance(out_A["U"], out_B["U"])
        max_eig_err = max(max_eig_err, eig_err)
        max_sub_err = max(max_sub_err, sub_err)
        assert eig_err < 1e-12 and sub_err < 1e-12, f"{dname} A/B 对拍超限: {eig_err}, {sub_err}"
        assert clustering_scores(out_A["labels"], out_B["labels"])["ARI"] == 1.0
    print(f"  [通过] 单测 ④：版本 A(不截零) 与版本 B 特征值误差 = {max_eig_err:.3e}, 子空间误差 = {max_sub_err:.3e} (< 1e-12)")
    print("=" * 100)


# ---------------------------------------------------------------------------
# 2. 单数据集 × 四场景 × 10 种子统一评测
# ---------------------------------------------------------------------------
def _warmup():
    spec = load_real_dataset("wine")
    dd, A, _, _ = prepare_real_distributed_case(spec, m=M_NODES, a=6, partition="random", seed=0)
    sig, _ = estimate_global_sigma(dd.X_list, sigma_scale=1.0, rng=np.random.default_rng(0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _ = centralized_sc(dd, spec.K, sig, seed=0)
        _ = proposed_sc(dd, spec.K, A, sig, r=spec.K, version="B", seed=0)


def evaluate_dataset(spec, summary_rows, md_lines):
    K = spec.K
    r = K
    a = 2 * K
    N0, d = spec.X.shape
    N_priv = N0 - a

    print(f"\n{'=' * 116}")
    print(f"【数据集】{spec.title} (N0={N0}, 评估私有点 N={N_priv}, d={d}, K={K}, m={M_NODES}, r={r}, a={a}, 预处理={spec.prep_mode})")
    print(f"{'=' * 116}")

    md_lines.extend([
        f"## 数据集：{spec.title}（`N0={N0}, N={N_priv}, d={d}, K={K}, m={M_NODES}, r={r}, a={a}`, 预处理：`{spec.prep_mode}`）",
        "",
    ])

    usps_dml_tradeoff_records = []

    for part_mode, sig_scale, scen_title in SCENARIOS:
        t_scen0 = time.perf_counter()
        method_runs = {}
        method_order = []
        fit_B_cache = []      # 缓存每次种子的 LLSA 拟合结果，若触发健康诊断灯则零重复通信补跑版本 A 截零
        trigger_flags = []

        is_usps_main = (spec.key == "usps" and part_mode == "random" and sig_scale == 1.0)

        for seed in SEEDS:
            dd, A, _, prep_info = prepare_real_distributed_case(
                spec, m=M_NODES, a=a, partition=part_mode, seed=seed
            )
            rng_sig = np.random.default_rng(10000 + seed)
            sigma, _ = estimate_global_sigma(dd.X_list, sigma_scale=sig_scale,
                                             weighted=True, rng=rng_sig)
            yt = dd.y_global_order

            # 初始化上传标量数：预处理充分统计量 m*(2d+1)（图像固定缩放为0） + 核宽估计每节点 (n_i, mean_dist) 共 2m
            init_scalars_dist = int(prep_info["upload_scalars"] + 2 * M_NODES)

            def push_rec(mname, out, main_up, init_up, lam_max=np.nan, rot_r=np.nan, sign_r=np.nan, trig=0.0):
                sc = clustering_scores(yt, out["labels"])
                c = out["cost"].as_dict()
                if mname not in method_runs:
                    method_runs[mname] = []
                    method_order.append(mname)
                method_runs[mname].append({
                    "ACC": sc["ACC"],
                    "ARI": sc["ARI"],
                    "NMI": sc["NMI"],
                    "main_upload": float(main_up),
                    "init_upload": float(init_up),
                    "lam_max": float(lam_max),
                    "rot_ratio": float(rot_r),
                    "sign_ratio": float(sign_r),
                    "triggered": float(trig),
                    "t_worker_ms": 1000.0 * c["time_max_worker"],
                    "t_parallel_ms": 1000.0 * c["time_parallel"],
                })

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                # 1. 集中式谱聚类（上界）
                o_cent = centralized_sc(dd, K, sigma, seed=seed)
                push_rec("集中式谱聚类(上界)", o_cent, main_up=N_priv * d, init_up=0)

                # 2. LLSA 版本 B（主力）
                o_llsa = proposed_sc(dd, K, A, sigma, r=r, version="B",
                                     use_procrustes=True, seed=seed)
                trig = bool((o_llsa["lam_max"] > 1.01) or (o_llsa["d_min"] <= 0.0))
                trigger_flags.append(trig)
                fit_B_cache.append((seed, yt, o_llsa, init_scalars_dist))
                llsa_main_up = (N_priv + M_NODES * a) * r
                push_rec(
                    f"LLSA(版本B主力,r={r})", o_llsa,
                    main_up=llsa_main_up, init_up=init_scalars_dist,
                    lam_max=o_llsa["lam_max"],
                    rot_r=o_llsa["health"]["rot_ratio_min"],
                    sign_r=o_llsa["health"]["sign_ratio_min"],
                    trig=1.0 if trig else 0.0,
                )

                # 3. LLSA 无对齐消融
                o_un = proposed_sc(dd, K, A, sigma, r=r, version="B",
                                   use_procrustes=False, seed=seed)
                push_rec(
                    f"LLSA(无对齐消融,r={r})", o_un,
                    main_up=llsa_main_up, init_up=init_scalars_dist,
                    lam_max=o_un["lam_max"],
                )

                # 4. Nyström 同秩 r=K
                o_nr = nystrom_sc(dd, K, sigma, landmarks=A, rank=r, seed=seed)
                push_rec(
                    f"Nyström(同秩r={r})", o_nr,
                    main_up=N_priv * o_nr["rank_used"], init_up=init_scalars_dist,
                )

                # 5. Nyström 全锚秩 a=2K
                o_na = nystrom_sc(dd, K, sigma, landmarks=A, rank=None, seed=seed)
                push_rec(
                    f"Nyström(全锚秩a={a})", o_na,
                    main_up=N_priv * o_na["rank_used"], init_up=init_scalars_dist,
                )

                # 6. DML 默认每节点 20 代表点（共 100 点）
                o_d20 = dml_sc(dd, K, sigma, n_codewords=20, seed=seed)
                push_rec(
                    "DML(c=20/节点,共100点)", o_d20,
                    main_up=o_d20["n_codewords_total"] * d, init_up=init_scalars_dist,
                )

                # 7. USPS 主实验追加高代表点预算 DML 对照 (c=50, c=80)
                if is_usps_main:
                    for c_extra in (50, 80):
                        o_dx = dml_sc(dd, K, sigma, n_codewords=c_extra, seed=seed)
                        push_rec(
                            f"DML(c={c_extra}/节点,共{M_NODES*c_extra}点)", o_dx,
                            main_up=o_dx["n_codewords_total"] * d, init_up=init_scalars_dist,
                        )

        # 若本场景下有任何种子触发 lam_max > 1.01 或非正度，自动补跑版本 A (clip_zero=True) 对照！
        n_trig = sum(trigger_flags)
        if n_trig > 0:
            clip_name = f"LLSA(版本A截零对照,触发{n_trig}/10)"
            idx_insert = method_order.index(f"LLSA(版本B主力,r={r})") + 1
            method_order.insert(idx_insert, clip_name)
            method_runs[clip_name] = []

            for seed, yt, o_llsa, init_up in fit_B_cache:
                t0_a = time.perf_counter()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    sc_a = server_sc_explicit(o_llsa["Phi_hat"], K, clip_zero=True, seed=seed)
                dt_server_a = time.perf_counter() - t0_a
                sc = clustering_scores(yt, sc_a["labels"])
                t_w = o_llsa["cost"].max_worker_time
                t_align = o_llsa["cost"].times.get("server_align", 0.0)
                method_runs[clip_name].append({
                    "ACC": sc["ACC"],
                    "ARI": sc["ARI"],
                    "NMI": sc["NMI"],
                    "main_upload": float((N_priv + M_NODES * a) * r),
                    "init_upload": float(init_up),
                    "lam_max": float(sc_a["lam_max"]),
                    "rot_ratio": float(o_llsa["health"]["rot_ratio_min"]),
                    "sign_ratio": float(o_llsa["health"]["sign_ratio_min"]),
                    "triggered": float(n_trig / 10.0),
                    "t_worker_ms": 1000.0 * t_w,
                    "t_parallel_ms": 1000.0 * (t_w + t_align + dt_server_a),
                })

        elapsed_s = time.perf_counter() - t_scen0
        print(f"\n>>> {spec.title} | {scen_title} [诊断触发: {n_trig}/10, 场景耗时 {elapsed_s:.1f}s]")
        hdr = (f"{'方法':<26}{'ACC':>16}{'ARI':>16}{'NMI':>16}"
               f"{'主上传标量':>11}{'初始化标量':>11}{'lam_max':>9}{'G-2/G0':>8}{'单机ms':>8}{'并行ms':>8}")
        print(hdr)
        print("-" * len(hdr))

        md_lines.extend([
            f"### {scen_title}（LLSA 健康诊断触发：`{n_trig}/10` 次）",
            "",
            "| 方法 | ACC | ARI | NMI | 主阶段上传标量 | 初始化上传标量 | `lam_max` | `G[-2]/G[0]` | `G[-1]/G[0]` | 单机最大(ms) | 并行墙钟(ms) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])

        for mname in method_order:
            g = aggregate_runs(method_runs[mname])
            acc_s = format_mean_std(g["ACC"], 3)
            ari_s = format_mean_std(g["ARI"], 3)
            nmi_s = format_mean_std(g["NMI"], 3)
            m_up = int(round(g["main_upload"][0]))
            i_up = int(round(g["init_upload"][0]))
            if np.isnan(g["lam_max"][0]):
                lm_s = "—"
            elif g["lam_max"][0] > 99.0:
                lm_s = f"{g['lam_max'][0]:.2e}"
            else:
                lm_s = f"{g['lam_max'][0]:.4f}"
            rr_s = "—" if np.isnan(g["rot_ratio"][0]) else f"{g['rot_ratio'][0]:.3f}"
            sr_s = "—" if np.isnan(g["sign_ratio"][0]) else f"{g['sign_ratio'][0]:.2e}"
            tw = g["t_worker_ms"][0]
            tp = g["t_parallel_ms"][0]

            print(f"{mname:<26}{acc_s:>16}{ari_s:>16}{nmi_s:>16}"
                  f"{m_up:>11d}{i_up:>11d}{lm_s:>9}{rr_s:>8}{tw:>8.1f}{tp:>8.1f}")
            md_lines.append(
                f"| {mname} | {acc_s} | {ari_s} | {nmi_s} | {m_up} | {i_up} | "
                f"{lm_s} | {rr_s} | {sr_s} | {tw:.1f} | {tp:.1f} |"
            )

            row_dict = {
                "dataset": spec.key,
                "N0": N0, "N_priv": N_priv, "d": d, "K": K, "m": M_NODES, "r": r, "a": a,
                "partition": part_mode,
                "sigma_scale": sig_scale,
                "scenario": scen_title,
                "method": mname,
                "ACC_mean": g["ACC"][0], "ACC_std": g["ACC"][1],
                "ARI_mean": g["ARI"][0], "ARI_std": g["ARI"][1],
                "NMI_mean": g["NMI"][0], "NMI_std": g["NMI"][1],
                "main_upload_scalars": m_up,
                "init_upload_scalars": i_up,
                "lam_max_mean": g["lam_max"][0],
                "rot_ratio_mean": g["rot_ratio"][0],
                "sign_ratio_mean": g["sign_ratio"][0],
                "diag_trigger_count": n_trig if mname.startswith("LLSA(版本B") else 0,
                "t_worker_ms": tw,
                "t_parallel_ms": tp,
            }
            summary_rows.append(row_dict)
            if is_usps_main and (mname.startswith("LLSA(版本B") or mname.startswith("DML(") or mname.startswith("集中式")):
                usps_dml_tradeoff_records.append(row_dict)

        md_lines.append("")

    return usps_dml_tradeoff_records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-tests", action="store_true", help="仅运行 4 项验收单元测试")
    parser.add_argument("--datasets", nargs="+", default=DATASETS_ALL, help="指定运行的数据集列表")
    args = parser.parse_args()

    include_usps = "usps" in [x.lower() for x in args.datasets]
    run_acceptance_unit_tests(include_usps=include_usps)
    if args.only_tests:
        return

    _warmup()
    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    usps_tradeoff = []
    md_lines = [
        "# 阶段 6（正式合流与修补版）：真实公开数据集分布式谱聚类验证报告",
        "",
        "## 实验协议与口径说明",
        "- **统一参数**：节点数 `m = 5`，截断秩 `r = K`，公共锚点数 `a = 2K`（在划分私有节点前独立随机留出并从评估集中彻底剔除，零重叠），随机种子 `0..9`（10 次独立重复，汇报均值 ± 样本标准差）。",
        "- **零泄露预处理**：",
        "  - 表格数据集（`Wine`, `Breast Cancer`）：采用 `distributed_zscore_standardize`，各节点仅上传 `(n_i, sum_x, sum_x2)` 共 `2d + 1` 个标量，服务器精确还原全局均值与标准差（与集中式 `StandardScaler` 误差 `< 1e-12`）；",
        "  - 图像数据集（`Digits`, `USPS`）：按固定物理像素域线性缩放到 `[0, 1]`，零预处理统计量通信。",
        "- **通信透明双口径**：`主阶段上传标量` 统计核心特征/代表点单轮上传标量数（集中式 `Nd`、LLSA `(N+ma)r`、Nyström `Nk`、DML `Cd`）；`初始化上传标量` 独立统计预处理充分统计量 `m(2d+1)` 与全局核宽估计 `2m`。",
        "",
    ]

    for dkey in args.datasets:
        spec = load_real_dataset(dkey)
        tr = evaluate_dataset(spec, summary_rows, md_lines)
        if tr:
            usps_tradeoff.extend(tr)

    if usps_tradeoff:
        md_lines.extend([
            "## 专项对比：USPS 主实验（`random, s=1.0`）DML 高代表点预算精度-通信权衡",
            "",
            "| 方法 | ACC | ARI | NMI | 主阶段上传标量 | 相对集中式上传占比 | 并行墙钟(ms) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        cent_up = next(r["main_upload_scalars"] for r in usps_tradeoff if r["method"].startswith("集中式"))
        for r in usps_tradeoff:
            pct = 100.0 * r["main_upload_scalars"] / cent_up
            md_lines.append(
                f"| {r['method']} | {r['ACC_mean']:.3f} ± {r['ACC_std']:.3f} | "
                f"{r['ARI_mean']:.3f} ± {r['ARI_std']:.3f} | "
                f"{r['NMI_mean']:.3f} ± {r['NMI_std']:.3f} | "
                f"**{r['main_upload_scalars']}** | {pct:.2f}% | {r['t_parallel_ms']:.1f} |"
            )
        md_lines.append("")

    csv_path = out_dir / "stage6_real_datasets_refined.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    md_path = out_dir / "stage6_real_datasets_refined.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print("\n" + "=" * 116)
    print(f"阶段 6 全量结果已落盘：\n  - {csv_path}\n  - {md_path}")
    print("=" * 116)


if __name__ == "__main__":
    main()
