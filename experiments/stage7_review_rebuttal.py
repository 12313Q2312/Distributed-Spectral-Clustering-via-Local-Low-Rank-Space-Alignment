"""Stage 7 paired ablations, alarm rules, perturbation bounds and communication."""
import os

for thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[thread_var] = "1"

import argparse
import csv
from functools import lru_cache
from pathlib import Path
import time
import warnings

import numpy as np
from sklearn.cluster import KMeans

from experiments import stage6_real_datasets as stage6
from src.metrics import clustering_scores
from src.proposed import local_factorize, procrustes_align, server_sc_dual

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "stage7_rebuttal"
DATASETS = tuple(stage6.DATASETS_ALL)
SEEDS = tuple(stage6.SEEDS)
METHODS = ("NoAlign_LLSA_B", "Aligned_F_kmeans", "Aligned_RowNormF_kmeans", "LLSA_B_full")
METRICS = ("ACC", "ARI", "NMI")


@lru_cache
def real_spec(name):
    return stage6.load_real_dataset(name)


def real_case(name, seed, partition, s, r):
    dd, anchors, _, _ = stage6.prepare_real_distributed_case(
        real_spec(name), m=stage6.M_NODES, a=2 * r, partition=partition, seed=seed
    )
    sigma, _ = stage6.estimate_global_sigma(
        dd.X_list, sigma_scale=s, weighted=True, rng=np.random.default_rng(10000 + seed)
    )
    return dd, anchors, sigma


def factorize_case(dd, A, sigma, r):
    factors = []
    durations = []
    for samples in dd.X_list:
        started = time.perf_counter()
        P, H, _ = local_factorize(samples, A, sigma, r)
        durations.append(time.perf_counter() - started)
        factors.append((P, H))
    Ps, Hs = zip(*factors)
    return Ps, Hs, max(durations)


def align_case(Ps, Hs):
    started = time.perf_counter()
    ref_idx = int(np.argmax([len(P) for P in Ps]))
    aligned, _, _, _ = procrustes_align(Ps, Hs, ref_idx)
    F = np.vstack(aligned)
    return F, time.perf_counter() - started


def aligned_factor(Ps, Hs):
    return align_case(Ps, Hs)[0]


def write_ablation(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: format(value, ".17g") if isinstance(value, (float, np.floating)) else value
                for key, value in row.items()
            })


def paired_ablation(dd, A, sigma, k, r, seed):
    Ps, Hs, _ = factorize_case(dd, A, sigma, r)
    F, _ = align_case(Ps, Hs)
    F_unit = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
    labels = (
        server_sc_dual(np.vstack(Ps), k, seed=seed, n_init=20)["labels"],
        KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(F),
        KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(F_unit),
        server_sc_dual(F, k, seed=seed, n_init=20)["labels"],
    )
    return {
        f"{name}_{metric}": score
        for name, prediction in zip(METHODS, labels)
        for metric, score in clustering_scores(dd.y_global_order, prediction).items()
    }


def run_ablation():
    main_rows, extra_rows = [], []
    for rank_extra, rows in ((0, main_rows), (2, extra_rows)):
        for name in DATASETS:
            spec = real_spec(name)
            k = spec.K
            r = k + rank_extra
            print("Ablation", name, "r =", r, flush=True)
            for seed in SEEDS:
                dd, A, sigma = real_case(name, seed, "random", 1.0, r)
                rows.append(dict(dataset=spec.title, seed=seed, rng_seed=seed, k=k, r=r,
                                 a=len(A), m=len(dd.X_list), s=1.0, sigma=sigma,
                                 **paired_ablation(dd, A, sigma, k, r, seed)))
    for r in (3, 5):
        for seed in SEEDS:
            dd, A, sigma = synthetic_case(seed, 450, 2.5, 0.5, 10, 2)
            extra_rows.append(dict(dataset="重叠高斯", seed=seed, rng_seed=2026+seed,
                                   k=3, r=r, a=10, m=2, s=0.5, sigma=sigma,
                                   **paired_ablation(dd, A, sigma, 3, r, seed)))
    assert len(main_rows) == 40 and len(extra_rows) == 60
    write_ablation(OUT / "stage7_same_factor_main_40seeds.csv", main_rows)
    write_ablation(OUT / "stage7_same_factor_rkplus2.csv", extra_rows)


def report_ablation():
    def read(name):
        with (OUT / name).open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    main = read("stage7_same_factor_main_40seeds.csv")
    extra = read("stage7_same_factor_rkplus2.csv")
    synth = [row for row in extra if row["dataset"] == "重叠高斯"]
    groups = (
        ("公开数据 r=k", main),
        ("公开数据 r=k+2", [row for row in extra if row["dataset"] != "重叠高斯"]),
        ("重叠高斯 r=3", [row for row in synth if row["r"] == "3"]),
        ("重叠高斯 r=5", [row for row in synth if row["r"] == "5"]),
    )
    lines = [
        "## 1. 同一份局部分解下的四路配对消融",
        "",
        "每个配置与种子对每个节点仅分解一次。四路共用本地因子和 KMeans 随机种子，n_init=20。表内为均值 ± 样本标准差。逐种子数据见 stage7_same_factor_main_40seeds.csv 和 stage7_same_factor_rkplus2.csv。",
        "",
        "公开数据使用 random、m=5、s=1.0000、a=2r。两种秩下的锚点数和私有样本数随配置改变。合成重叠高斯固定 N=450、m=2、a=10、s=0.5000、std=2.5000，生成种子为 2026 加重复编号。",
        "",
        "| 协议 | 数据集 | 分支 | ACC | ARI | NMI |",
        "|---|---|---|---:|---:|---:|",
    ]
    for protocol, rows in groups:
        for dataset in dict.fromkeys(row["dataset"] for row in rows):
            subset = [row for row in rows if row["dataset"] == dataset]
            for method in METHODS:
                cells = []
                for metric in METRICS:
                    vals = np.array([float(row[f"{method}_{metric}"]) for row in subset])
                    cells.append(f"{vals.mean():.4f} ± {vals.std(ddof=1):.4f}")
                lines.append(f"| {protocol} | {dataset} | {method} | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "差值为 LLSA_B_full 减去对应对照。同一种子的差值绝对值不超过 1.0000e-12 计为平。",
        "",
        "| 协议 | 对照 | 指标 | 胜/总 | 平/总 | 负/总 | 均值差 | 最小 | 最大 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for protocol, rows in groups:
        for method in METHODS[:-1]:
            for metric in METRICS:
                d = np.array([float(row[f"LLSA_B_full_{metric}"]) - float(row[f"{method}_{metric}"]) for row in rows])
                win = np.count_nonzero(d > 1e-12)
                loss = np.count_nonzero(d < -1e-12)
                n = len(d)
                lines.append(f"| {protocol} | {method} | {metric} | {win}/{n} | "
                             f"{n-win-loss}/{n} | {loss}/{n} | {d.mean():+.4f} | {d.min():+.4f} | {d.max():+.4f} |")
    return "\n".join(lines)
from src.data import make_gaussian_blobs, sample_anchors, split_data
from src.kernels import estimate_global_sigma

def synthetic_case(seed, n, std, s, a, m):
    rng = np.random.default_rng(2026 + seed)
    X, y, centers = make_gaussian_blobs(n, 3, d=2, cluster_std=std, rng=rng)
    pool_size = 300 if n == 180 else 400
    Xp, yp, _ = make_gaussian_blobs(pool_size, 3, d=2, cluster_std=std, centers=centers, rng=rng)
    dd = split_data(X, y, m, mode="balanced", rng=rng)
    A, _ = sample_anchors(Xp, yp, a, mode="random", rng=rng)
    sigma, _ = estimate_global_sigma(dd.X_list, sigma_scale=s, rng=rng)
    return dd, A, sigma

def run_bounds():
    from scipy.linalg import subspace_angles
    from src.kernels import gaussian_kernel
    rows=[]
    cases=(("三簇基准_s1",180,1.,1.,6,2),("三簇基准_s05",180,1.,.5,6,2),
           ("重叠高斯",450,2.5,.5,6,2))
    for label,n,std,s,a,m in cases:
        for seed in SEEDS:
            print("bounds",label,seed,flush=True)
            dd,A,sigma=synthetic_case(seed,n,std,s,a,m)
            Ps,Hs,_=factorize_case(dd,A,sigma,3)
            F=aligned_factor(Ps,Hs)
            X=np.vstack(dd.X_list)
            W=gaussian_kernel(X,X,sigma); W=.5*(W+W.T)
            d=W.sum(1); dmin=float(d.min())
            S=W/np.sqrt(np.maximum(d,1e-12))[:,None]/np.sqrt(np.maximum(d,1e-12))[None,:]
            Wh=F@F.T; dh=Wh.sum(1); dhmin=float(dh.min())
            Sh=Wh/np.sqrt(np.maximum(dh,1e-12))[:,None]/np.sqrt(np.maximum(dh,1e-12))[None,:]
            delta=float(np.linalg.norm(Wh-W,2)); u=float(np.max(np.abs(dh-d)))
            actual=float(np.linalg.norm(Sh-S,2)); d0=min(dmin,dhmin)
            xi1=delta/dhmin+u/dhmin*(2+u/dhmin) if dhmin>0 else float("inf")
            xi2=(delta+2*u)/d0 if d0>0 else float("inf")
            # Eq. (25) in the supplied draft (Proposition 4), using the kernel
            # perturbation quantities from Proposition 3.
            xip=delta/d0+float(np.linalg.norm(W,2))*u/(d0*d0) if d0>0 else float("inf")
            evals,U=np.linalg.eigh(S); idx=np.argsort(evals)[::-1]
            g=float(evals[idx[2]]-evals[idx[3]])
            evalh,Uh=np.linalg.eigh(Sh); idxh=np.argsort(evalh)[::-1]
            angles=subspace_angles(U[:,idx[:3]],Uh[:,idxh[:3]])
            rows.append(dict(case=label,seed=seed,rng_seed=2026+seed,n=n,k=3,m=m,a=a,r=3,s=s,sigma=sigma,
              g=g,delta=delta,u=u,d_min=dmin,dhat_min=dhmin,actual_S_err=actual,
              xi_norm1=xi1,xi_norm2=xi2,xi_paper=xip,
              sinTheta_2=float(np.sin(angles).max()),sinTheta_F=float(np.linalg.norm(np.sin(angles))),
              pass_xi1=int(xi1<g/2),pass_xi2=int(xi2<g/2),
              pass_xi_paper=int(xip<g/2),pass_actual=int(actual<g/2)))
    with (OUT/"stage7_bound_diagnostics.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)


def report_bounds():
    with (OUT/"stage7_bound_diagnostics.csv").open(newline="",encoding="utf-8") as f: rows=list(csv.DictReader(f))
    fields=("g","delta","u","d_min","dhat_min","actual_S_err","xi_norm1","xi_norm2","xi_paper","sinTheta_2","sinTheta_F")
    out=["## 3. 命题误差界的量级诊断","",
         "每组 10 个独立重复。下表给出逐种子量的均值 / 中位数。`xi_paper` 对应所给论文稿命题 4 式 (25)，即 δ/d₀ + ‖W‖₂u/d₀²，其中 δ 和 u 来自命题 3 的核误差与度误差。谱间隙按集中式 S 的 λ₃−λ₄ 计算，sinΘ 使用前 3 维特征子空间的最大主角正弦和 Frobenius 正弦范数。","",
         "| 模拟 | 量 | 均值 | 中位数 |","|---|---|---:|---:|"]
    for case in dict.fromkeys(x["case"] for x in rows):
        subset=[x for x in rows if x["case"]==case]
        for field in fields:
            values=np.array([float(x[field]) for x in subset])
            out.append(f"| {case} | {field} | {values.mean():.4f} | {np.median(values):.4f} |")
        out.append(f"| {case} | 满足 xi_norm1 < g/2 | {sum(int(x['pass_xi1']) for x in subset)}/10 | — |")
        out.append(f"| {case} | 满足 xi_norm2 < g/2 | {sum(int(x['pass_xi2']) for x in subset)}/10 | — |")
        out.append(f"| {case} | 满足 xi_paper < g/2 | {sum(int(x['pass_xi_paper']) for x in subset)}/10 | — |")
        out.append(f"| {case} | 满足 actual_S_err < g/2 | {sum(int(x['pass_actual']) for x in subset)}/10 | — |")
    out.extend(["","逐种子原始数值保存在 stage7_bound_diagnostics.csv。度非正时按 1e-12 保护计算归一化矩阵，理论 xi 记为无穷并判定未满足。"])
    return "\n".join(out)


def run_autoswitch():
    rows=[]; single=[]
    # Export the two single-stress regimes from the historical Stage 6 aggregate.
    stage6_path=ROOT/"results"/"stage6_real_datasets_refined.csv"
    with stage6_path.open(newline="",encoding="utf-8-sig") as f:
        historical=list(csv.DictReader(f))
    for row in historical:
        if (row["partition"],row["sigma_scale"]) not in (("random","0.5"),("feature_shift","1.0")):
            continue
        if row["method"] not in ("集中式谱聚类(上界)","LLSA(版本B主力,r="+row["r"]+")","DML(c=20/节点,共100点)"):
            continue
        method="Centralized" if row["method"].startswith("集中式") else "LLSA_B" if row["method"].startswith("LLSA") else "DML"
        single.append(dict(dataset=row["dataset"],regime=row["partition"]+"_s"+row["sigma_scale"],
                           method=method,ACC_mean=row["ACC_mean"],ACC_std=row["ACC_std"],
                           ARI_mean=row["ARI_mean"],ARI_std=row["ARI_std"],
                           NMI_mean=row["NMI_mean"],NMI_std=row["NMI_std"],
                           time_parallel_ms=row["t_parallel_ms"]))
    for name in DATASETS:
        spec=real_spec(name)
        print(f"autoswitch {name}", flush=True)
        for seed in SEEDS:
            dd,A,sigma=real_case(name,seed,"feature_shift",.5,spec.K)
            Ps,Hs,local_time=factorize_case(dd,A,sigma,spec.K)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                F, align_time = align_case(Ps, Hs)
                t=time.perf_counter(); B=server_sc_dual(F,spec.K,seed=seed,n_init=20); tb=time.perf_counter()-t
                alarm = B["lam_max"] > 1.01 or B["d_min"] <= 0
                t=time.perf_counter(); Aout=stage6.server_sc_explicit(F,spec.K,clip_zero=True,seed=seed,n_init=20); ta=time.perf_counter()-t
            shared = local_time + align_time
            sb=clustering_scores(dd.y_global_order,B["labels"]); sa=clustering_scores(dd.y_global_order,Aout["labels"])
            chosen=sa if alarm else sb
            increment = ta if alarm else 0.0
            rows.append(dict(dataset=spec.title,seed=seed,rng_seed=seed,partition="feature_shift",s=.5,sigma=sigma,
             alarm=int(alarm),lam_max_B=B["lam_max"],lam_max_A=Aout["lam_max"],
             d_min_B=B["d_min"],d_min_A=Aout["d_min"],
             time_B_ms=1000*(shared+tb),time_A_ms=1000*(shared+ta),
             time_A_server_ms=1000*ta,time_A_increment_ms=1000*increment,
             AutoSwitch_time_ms=1000*(shared+tb+increment),
             B_ACC=sb["ACC"],B_ARI=sb["ARI"],B_NMI=sb["NMI"],
             A_clip_ACC=sa["ACC"],A_clip_ARI=sa["ARI"],A_clip_NMI=sa["NMI"],
             AutoSwitch_ACC=chosen["ACC"],AutoSwitch_ARI=chosen["ARI"],AutoSwitch_NMI=chosen["NMI"]))
    assert len(rows) == 40 and len(single) == 24
    with (OUT/"stage7_autoswitch_per_seed.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    with (OUT/"stage7_single_stress_summary.csv").open("w",newline="",encoding="utf-8") as f:
        fields=list(single[0].keys());w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(single)


def report_autoswitch():
    with (OUT/"stage7_autoswitch_per_seed.csv").open(newline="",encoding="utf-8") as f: rows=list(csv.DictReader(f))
    with (OUT/"stage7_single_stress_summary.csv").open(newline="",encoding="utf-8") as f: single=list(csv.DictReader(f))
    out=["## 2. 逐种子截零自动切换与单压力统一指标","",
         "双重压力告警沿用 Stage 6 条件：lam_max > 1.0100 或 d_min <= 0。每种子先计算 B，再在同一 F 上计算显式截零 A。耗时为最大节点本地分解时间、共享对齐时间与服务器耗时之和。AutoSwitch 告警时附加 A 的服务器增量耗时。","",
         "### 全部种子的策略均值","","| 数据集 | 告警种子 n/10 | 策略 | ARI | ACC | NMI | 平均耗时 ms |","|---|---:|---|---:|---:|---:|---:|"]
    for dataset in dict.fromkeys(x["dataset"] for x in rows):
        sub=[x for x in rows if x["dataset"]==dataset]; alarms=[int(x["seed"]) for x in sub if x["alarm"]=="1"]
        for label,prefix,timekey in (("Always_B","B","time_B_ms"),("AutoSwitch_True","AutoSwitch","AutoSwitch_time_ms"),("Always_A_clip","A_clip","time_A_ms")):
            vals=[f"{np.mean([float(x[prefix+'_'+m]) for x in sub]):.4f}" for m in ("ARI","ACC","NMI")]
            out.append(f"| {dataset} | {len(alarms)}/10 ({','.join(map(str,alarms)) or '无'}) | {label} | "+" | ".join(vals)+f" | {np.mean([float(x[timekey]) for x in sub]):.4f} |")
    out.extend(["","### 告警与未告警子集的严格配对","","A−B 是在同一因子 F、同一批种子上逐种子计算后求均值。","",
      "| 数据集 | 子集 | 种子 | n | B ARI | A ARI | 差 | B ACC | A ACC | 差 | B NMI | A NMI | 差 | B ms | A ms | 差 ms |","|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for dataset in dict.fromkeys(x["dataset"] for x in rows):
        sub=[x for x in rows if x["dataset"]==dataset]
        for label,chosen in (("告警",[x for x in sub if x["alarm"]=="1"]),("未告警",[x for x in sub if x["alarm"]=="0"])):
            if not chosen: out.append(f"| {dataset} | {label} | — | 0 | — | — | — | — | — | — | — | — | — | — | — | — |");continue
            c=[dataset,label,",".join(x["seed"] for x in chosen),str(len(chosen))]
            for metric in ("ARI","ACC","NMI"):
                b=np.mean([float(x["B_"+metric]) for x in chosen]);a=np.mean([float(x["A_clip_"+metric]) for x in chosen])
                c += [f"{b:.4f}",f"{a:.4f}",f"{a-b:+.4f}"]
            tb=np.mean([float(x["time_B_ms"]) for x in chosen]);ta=np.mean([float(x["time_A_ms"]) for x in chosen])
            c += [f"{tb:.4f}",f"{ta:.4f}",f"{ta-tb:+.4f}"];out.append("| "+" | ".join(c)+" |")
    out.extend(["","### random s=0.5000 与 feature_shift s=1.0000 的统一指标","","数值导出自 Stage 6 历史汇总 CSV。每格为 10 个种子的均值 ± 样本标准差。","","| 数据集 | 场景 | 方法 | ARI | ACC | NMI | 平均并行 ms |","|---|---|---|---:|---:|---:|---:|"])
    for dataset in dict.fromkeys(x["dataset"] for x in single):
        for regime in dict.fromkeys(x["regime"] for x in single if x["dataset"]==dataset):
            for method in ("Centralized","LLSA_B","DML"):
                sub=[x for x in single if x["dataset"]==dataset and x["regime"]==regime and x["method"]==method]
                if not sub: continue
                cells=[]
                for metric in ("ARI","ACC","NMI"):
                    cells.append(f"{float(sub[0][metric+'_mean']):.4f} ± {float(sub[0][metric+'_std']):.4f}")
                t=np.mean([float(x["time_parallel_ms"]) for x in sub])
                label = {"random_s0.5": "random s=0.5000", "feature_shift_s1.0": "feature_shift s=1.0000"}[regime]
                out.append(f"| {dataset} | {label} | {method} | "+" | ".join(cells)+f" | {t:.4f} |")
    return "\n".join(out)


def report_communication():
    N,m,d,k,r,a=10000,10,2,3,3,10
    synth=[
      ("LLSA B",0,0,(N+m*a)*r,0),
      ("Nyström same rank",0,0,N*r,m*a*r),
      ("DML c=25",0,0,m*25*d,m*25),
    ]
    out=["## 4. 通信标量方向拆账","",
      "主阶段根据 `src/proposed.py` 和 `src/baselines.py` 的 `add_comm` 调用按方向拆分。广播按每个接收节点各计一份。","",
      "### 阶段 5d 合成 N=10000（表 5 计数范围）","","| 方法 | 初始化上行 | 初始化下行 | 主阶段上行 | 主阶段下行 | 上行合计 | 总计 |","|---|---:|---:|---:|---:|---:|---:|"]
    for name,iu,idn,up,down in synth:
        out.append(f"| {name} | {iu} | {idn} | {up} | {down} | {iu+up} | {iu+idn+up+down} |")
    out.extend(["","论文表 5 中 LLSA 的 30,300 全部是因子上行。同秩 Nyström 的 30,300 等于 30,000 个嵌入上行加 300 个投影矩阵下行。DML 每节点 25 个二维中心上行 500，代表点标签下行 250。阶段 5d 的计数器只包住方法调用，初始化列的 0 代表该阶段的记账范围。若按部署协议另计核宽协商，三种方法均追加 20 个初始化上行和 10 个初始化下行。","",
      "### 阶段 6 四数据集（按协议补足初始化广播）","",
      "初始化上行取 Stage 6 主实验记录。初始化下行计全局核宽每节点 1 个，Wine 与 Breast Cancer 再计 `src/real_data.py` 的均值与尺度广播 2md。公共锚点按预置计算。如实际由服务器分发，LLSA 与 Nyström 另加 mad 个下行标量，USPS 对应 25,600。DML 的 c=50、80 由源码的 cᵢ=min(c,nᵢ) 推算，Stage 6 仅在 USPS 实跑这两个扩展预算。","",
      "| 数据集 | 方法 | 初始化上行 | 初始化下行 | 主阶段上行 | 主阶段下行 | 上行合计 | 总计 |","|---|---|---:|---:|---:|---:|---:|---:|"])
    with (ROOT/"results"/"stage6_real_datasets_refined.csv").open(newline="",encoding="utf-8-sig") as f:
        stage6_rows=list(csv.DictReader(f))
    for dataset in ("wine","breast_cancer","digits","usps"):
        ref=next(x for x in stage6_rows if x["dataset"]==dataset and x["partition"]=="random" and x["sigma_scale"]=="1.0" and x["method"].startswith("LLSA(版本B"))
        N=int(ref["N_priv"]);d=int(ref["d"]);k=int(ref["K"]);r=int(ref["r"]);a=int(ref["a"]);m=int(ref["m"])
        init=int(ref["init_upload_scalars"])
        init_down = m + (2*m*d if dataset in ("wine", "breast_cancer") else 0)
        sizes=[N//m+(i<N%m) for i in range(m)]
        configs=[("LLSA B",(N+m*a)*r,0)]
        configs.append(("Nyström same rank",N*r,m*a*r))
        configs.append(("Nyström full anchor rank",N*a,m*a*a))
        for c in (20,50,80):
            count=sum(min(c,n_i) for n_i in sizes)
            configs.append((f"DML c={c}",count*d,count))
        for method,up,down in configs:
            out.append(f"| {dataset} | {method} | {init} | {init_down} | {up} | {down} | {init+up} | {init+init_down+up+down} |")
    out.extend(["","DML c=50、80 在 Wine 上被每节点私有样本数限制为 172 个中心，在其余三个数据集不受该限制。","",
      "### 表 5 与表 7 的口径差异","","表 5 用 `comm_floats` 汇总主阶段的上行和下行。表 7 单列主阶段上行和初始化上行。以 USPS 为例，LLSA、同秩 Nyström、全锚秩 Nyström、DML c=20 的主阶段上行分别为 93,780、92,780、185,560、25,600，初始化上行均为 10。表 7 的两列之外还有 Nyström 投影下行 1,000 或 2,000，及 DML 标签下行 100。表 7 也未列初始化广播。", ""])
    return "\n".join(out)


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--task",choices=("ablation","autoswitch","bounds","communication","all"),default="all")
    task=parser.parse_args().task
    OUT.mkdir(parents=True, exist_ok=True)
    if task in ("ablation","all"): run_ablation()
    if task in ("autoswitch","all"): run_autoswitch()
    if task in ("bounds","all"): run_bounds()
    sections=[]
    if (OUT/"stage7_same_factor_main_40seeds.csv").exists(): sections.append(report_ablation())
    if (OUT/"stage7_autoswitch_per_seed.csv").exists(): sections.append(report_autoswitch())
    if (OUT/"stage7_bound_diagnostics.csv").exists(): sections.append(report_bounds())
    sections.append(report_communication())
    (OUT/"summary.md").write_text("# Stage 7 审稿意见补测与口径核查\n\n"+"\n\n".join(sections)+"\n",encoding="utf-8")

