"""Reproduce the four Stage 8 reviewer checks: python -m experiments.stage8_reviewer_checks."""
from pathlib import Path
import csv
import hashlib
import os
import tempfile

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import scipy
import sklearn
from scipy.linalg import subspace_angles
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari

from experiments import stage7_review_rebuttal as s7
from src.baselines import centralized_sc
from src.kernels import gaussian_kernel
from src.proposed import procrustes_align, server_sc_dual
from src.spectral import rownorm_kmeans

OUT = s7.ROOT / "results" / "stage8_reviewer"
WHITE = "Aligned_Whitened_RowNorm_kmeans"


def factor_blocks(data, anchors, sigma, r):
    private, shared, _ = s7.factorize_case(data, anchors, sigma, r)
    return private, shared


def aligned(private, shared, ref):
    blocks, anchor_blocks, _, _ = procrustes_align(private, shared, ref)
    residual = max(np.linalg.norm(block - shared[ref], "fro") for block in anchor_blocks)
    return np.vstack(blocks), float(residual)


def full_ari(data, factor, k, seed):
    return ari(data.y_global_order, server_sc_dual(factor, k, seed=seed, n_init=20)["labels"])


def split_hash(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def ids(data):
    info = data.info
    return dict(anchors_sha256=split_hash(info["anchor_orig_idx"]),
                private_sha256=split_hash(np.sort(np.concatenate(info["priv_orig_idx_list"]))))


def public_checks():
    whitening, ranks = [], []
    for name in s7.DATASETS:
        spec = s7.real_spec(name)
        k = spec.K
        for seed in s7.SEEDS:
            data, anchors, sigma = s7.real_case(name, seed, "random", 1.0, k)
            private, shared = factor_blocks(data, anchors, sigma, k)
            F, _ = aligned(private, shared, int(np.argmax(data.sizes)))
            vals, basis = np.linalg.eigh(F.T @ F)
            if vals[0] <= np.finfo(float).eps * k * vals[-1]:
                raise ValueError(f"Singular whitening metric: {name}, seed={seed}")
            whitened = (F @ basis) / np.sqrt(vals)
            direct = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(F)
            ordinary = ari(data.y_global_order, rownorm_kmeans(whitened, k, seed=seed, n_init=20))
            full = full_ari(data, F, k, seed)
            whitening.append(dict(dataset=spec.title, seed=seed, k=k, a=len(anchors), sigma=sigma,
                                  **ids(data), Aligned_F=ari(data.y_global_order, direct),
                                  **{WHITE: ordinary}, Full_LLSA_B=full, paired_delta=full-ordinary))

            # Prepare once: the shard indices, preprocessing, actual bandwidth and anchors
            # are shared by both rank settings, while each rank uses its normal solver.
            data, anchors, sigma = s7.real_case(name, seed, "random", 1.0, k+2)
            row = dict(dataset=spec.title, seed=seed, k=k, a=len(anchors), n=sum(data.sizes),
                       sigma=sigma, **ids(data))
            for rank, column in ((k, "ARI_k"), (k+2, "ARI_kplus2")):
                private, shared = factor_blocks(data, anchors, sigma, rank)
                F, _ = aligned(private, shared, int(np.argmax(data.sizes)))
                row[column] = full_ari(data, F, k, seed)
            row["paired_delta"] = row["ARI_kplus2"] - row["ARI_k"]
            ranks.append(row)
        print(f"Completed public checks: {spec.title}", flush=True)
    return whitening, ranks


def reference_checks():
    settings, references, best = [], [], []
    k = s7.real_spec("breast_cancer").K
    for seed in s7.SEEDS:
        random, A, sr = s7.real_case("breast_cancer", seed, "random", 1.0, k)
        shift, B, ss = s7.real_case("breast_cancer", seed, "feature_shift", 1.0, k)
        assert ids(random) == ids(shift)
        np.testing.assert_allclose(A, B)
        for setting, data, anchors, sigma in (("a", random, A, sr), ("b", shift, B, ss), ("c", shift, B, sr)):
            private, shared = factor_blocks(data, anchors, sigma, k)
            default = int(np.argmax(data.sizes))
            by_ref = []
            for ref in (range(len(private)) if setting == "c" else [default]):
                F, residual = aligned(private, shared, ref)
                by_ref.append(dict(seed=seed, ref=ref, ARI=full_ari(data, F, k, seed),
                                   max_anchor_residual_F=residual))
            current = next(row for row in by_ref if row["ref"] == default)
            central = centralized_sc(data, k, sigma, seed=seed)["labels"]
            settings.append(dict(seed=seed, setting=setting, sigma=sigma, default_ref=default,
                                 **ids(data), centralized=ari(data.y_global_order, central),
                                 Full_LLSA_B=current["ARI"]))
            if setting == "c":
                references.extend(by_ref)
                best.append(max(by_ref, key=lambda row: row["ARI"]))
    return settings, references, best


def synthetic_checks():
    runs, nodes = [], []
    norm = lambda matrix: np.linalg.norm(matrix, 2)
    for case, n, std, s in (("三簇 1.0",180,1.,1.), ("三簇 0.5",180,1.,.5), ("重叠 0.5",450,2.5,.5)):
        for seed in s7.SEEDS:
            data, A, sigma = s7.synthetic_case(seed, n, std, s, 6, 2)
            all_x = np.vstack([*data.X_list, A])
            W_all = gaussian_kernel(all_x, all_x, sigma)
            vals, U = np.linalg.eigh(W_all)
            # Roundoff-sized negative eigenvalues of this Gaussian Gram matrix.
            if vals[0] < -1e-12 * vals[-1]:
                raise ValueError("W_all is numerically indefinite")
            T = U * np.sqrt(np.maximum(vals, 0))
            Tx, Ta = T[:n], T[n:]
            local = np.split(Tx, np.cumsum(data.sizes)[:-1])
            bases, private, shared, tails = [], [], [], []
            for X in local:
                _, singular, Vt = np.linalg.svd(np.vstack([X, Ta]), full_matrices=False)
                V = Vt[:3].T
                bases.append(V)
                private.append(X @ V)
                shared.append(Ta @ V)
                tails.append(singular[3]**2)
            ref = int(np.argmax(data.sizes))
            aligned_x, aligned_a, _, _ = procrustes_align(private, shared, ref)
            F = np.vstack(aligned_x)
            Vb, B = bases[ref], shared[ref]
            beta = np.linalg.svd(B, compute_uv=False)[-1]
            if beta <= 0:
                raise ValueError("Proposition 3 needs full anchor rank")
            Z = Tx @ Vb
            complement = Tx - Z @ Vb.T
            coverage = norm(complement)**2
            etas = []
            for i, X in enumerate(local):
                e = norm(aligned_a[i]-B)
                h = norm((X-(X @ Vb) @ Vb.T) @ Ta.T)
                eta = 0.0 if i == ref else (norm(private[i])*e + tails[i]+h)/beta
                error = norm(aligned_x[i]-X @ Vb)
                assert error <= eta + 1e-9
                etas.append(eta)
                nodes.append(dict(case=case, seed=seed, node=i, is_ref=int(i==ref),
                                  beta=beta, tau=tails[i], e=e, h=h, eta=eta, coord_error=error))
            eta = np.linalg.norm(etas)
            bound = coverage + (2*norm(Z)+eta)*eta
            W, Wh = W_all[:n,:n], F @ F.T
            d, dh = W.sum(1), Wh.sum(1)
            d0 = min(d.min(), dh.min())
            assert d0 > 1e-12
            S = W / np.sqrt(d[:,None]*d[None,:])
            Sh = Wh / np.sqrt(dh[:,None]*dh[None,:])
            delta = norm(Wh-W)
            u = np.max(np.abs(dh-d))
            xi = delta/d0 + norm(W)*u/d0**2
            spec, eigvec = np.linalg.eigh(S)
            _, approx = np.linalg.eigh(Sh)
            gap = spec[-3]-spec[-4]
            angle = np.sin(subspace_angles(eigvec[:,-3:], approx[:,-3:])).max()
            matrix_error = norm(Sh-S)
            certified = xi < gap/2
            assert delta <= bound+1e-9 and matrix_error <= xi+1e-9
            assert not certified or angle <= xi/(gap-xi)+1e-9
            runs.append(dict(case=case, seed=seed, n=n, s=s, sigma=sigma, ref=ref, beta=beta,
                             coverage=coverage, eta=eta, bound25=bound, delta=delta, u=u,
                             d0=d0, gap=gap, xi=xi, actual_S_err=matrix_error,
                             sinTheta_2=angle, certified=int(certified)))
    return runs, nodes


def summarize(whitening, ranks, settings, references, best, runs, nodes):
    lines = ["# Stage 8 审稿补测", "",
             "各组使用种子 0–9。公开数据沿用 Stage 7 的锚点、分片、核宽估计与 k-means 初始化（20 次）。",
             "", "## 1. 表 9：普通白化对照", "",
             "同一份对齐因子 F 分别送入三个分支。末列先按种子相减，再求均值，保留双精度输出。"]

    def table(headers, rows):
        lines.extend(["", "| " + " | ".join(headers) + " |", "|"+"---|"*len(headers)])
        for row in rows:
            lines.append("| "+" | ".join(str(x) for x in row)+" |")

    def groups(rows, key):
        return [(value, [row for row in rows if row[key] == value])
                for value in dict.fromkeys(row[key] for row in rows)]

    def mean(rows, column):
        return float(np.mean([row[column] for row in rows]))

    def avg(rows, column):
        return f"{mean(rows,column):.6f}"

    def pair(rows, column):
        return f"{avg(rows,column)} / {np.median([row[column] for row in rows]):.6f}"

    table(["数据集","Aligned_F ARI","普通白化后行归一化 ARI","完整 B ARI","完整 B − 普通白化"],
          [(name,avg(g,"Aligned_F"),avg(g,WHITE),avg(g,"Full_LLSA_B"),repr(mean(g,"paired_delta")))
           for name,g in groups(whitening,"dataset")])
    lines.extend(["","## 2. Breast Cancer：固定核宽与参考节点","",
                  "同一种子使用相同的锚点和私有样本集合。下表使用默认参考节点（最大分片，等大时取首个）。"])
    names = {"a":"随机切分＋重估核宽","b":"偏移切分＋重估核宽","c":"偏移切分＋沿用随机切分核宽"}
    table(["设置","平均 σ","集中式 ARI","完整 B ARI"],
          [(names[key],avg(g,"sigma"),avg(g,"centralized"),avg(g,"Full_LLSA_B"))
           for key,g in groups(settings,"setting")])
    lines.extend(["","在设置 (c) 中复用同一次局部分解。残差为每种子各节点锚点对齐误差的最大 Frobenius 范数，再跨种子取均值。"])
    ref_groups = groups(references,"ref")
    table(["参考节点 b","平均 ARI","平均最大残差"],
          [(b,avg(g,"ARI"),avg(g,"max_anchor_residual_F")) for b,g in ref_groups]
          + [("逐种子最优",avg(best,"ARI"),avg(best,"max_anchor_residual_F"))])
    b,g = max(ref_groups, key=lambda item: mean(item[1],"ARI"))
    lines.extend(["",f"按十种子平均 ARI 选择同一个参考节点，最佳为 b = {b}（{avg(g,'ARI')}）。逐种子最优按真实标签事后选取，并列取最小编号，仅用于定位。逐种子编号和对应残差见 best_reference.csv。",
                  "","## 3. 表 9：固定样本与锚点后增秩","",
                  "每种子只生成一次分片、公共锚点及实际核宽，固定 a = 2(k+2)，两个秩分别运行完整版本 B。"])
    table(["数据集","a","私有样本数","r=k ARI","r=k+2 ARI","配对平均差"],
          [(name,g[0]["a"],g[0]["n"],avg(g,"ARI_k"),avg(g,"ARI_kplus2"),avg(g,"paired_delta"))
           for name,g in groups(ranks,"dataset")])
    lines.extend(["","## 4. 表 4：命题 3 至命题 4 的误差传播","",
                  "每格为均值 / 中位数。每组 10 个种子、2 个节点、6 个锚点、r=k=3。三簇 N=180、std=1，重叠高斯 N=450、std=2.5。"])
    table(["场景","β","式 (25) 核上界","实测核误差 δ","命题 4 的 ξ","实测 ‖sinΘ‖₂"],
          [(case,*(pair(g,c) for c in ("beta","bound25","delta","xi","sinTheta_2")))
           for case,g in groups(runs,"case")])
    lines.extend(["","式 (24) 的节点量同样按均值 / 中位数列出。节点 0 是参考节点，其 η 按命题取 0。"])
    table(["场景","节点","τᵢ","eᵢ","hᵢ","ηᵢ"],
          [(case,i,*(pair(g,c) for c in ("tau","e","h","eta")))
           for case,case_rows in groups(nodes,"case") for i,g in groups(case_rows,"node")])
    counts = "、".join(f"{case} {sum(r['certified'] for r in g)}/10" for case,g in groups(runs,"case"))
    lines.extend(["",f"30/30 次均满足实测 δ ≤ 式 (25) 上界。ξ 使用实测 δ 和度误差 u；ξ 界定归一化矩阵误差。只有 ξ < g/2 时，ξ/(g−ξ) 才给出子空间界。满足条件的次数为{counts}。",
                  "",f"运行环境：NumPy {np.__version__}、SciPy {scipy.__version__}、scikit-learn {sklearn.__version__}，单线程。复现命令：`python -m experiments.stage8_reviewer_checks`。"])
    return "\n".join(lines)+"\n"


def main():
    whitening, ranks = public_checks()
    settings, references, best = reference_checks()
    runs, nodes = synthetic_checks()
    outputs = dict(whitening=whitening, controlled_rank=ranks, fixed_bandwidth=settings,
                   reference_nodes=references, best_reference=best, bounds=runs, bound_nodes=nodes)
    assert [len(rows) for rows in outputs.values()] == [40,40,30,50,10,30,60]
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as temporary:
        staging = Path(temporary)
        for name, rows in outputs.items():
            with (staging / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
        summary = summarize(whitening, ranks, settings, references, best, runs, nodes)
        (staging/"summary.md").write_text(summary, encoding="utf-8")
        for filename in [*(f"{name}.csv" for name in outputs), "summary.md"]:
            (staging/filename).replace(OUT/filename)
    print(summary)


if __name__ == "__main__":
    main()
