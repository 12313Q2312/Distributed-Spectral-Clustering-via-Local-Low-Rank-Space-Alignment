"""Offline tests. Cross-worker matrix products are never used by the estimator."""
from verify import (K, factors, graph, samples, synthetic, threadpool_limits,
                    load_wine, load_breast_cancer, load_digits)
import pandas as pd
import numpy as np
from scipy.linalg import eigh, svdvals


def excess(M):
    return 2 * np.maximum(np.linalg.eigvalsh((M + M.T) / 2), 0).sum()


def bracket(F, W, levels=3):
    """Nested trial spaces. Truncating small positive Gram directions is conservative."""
    U, s, _ = np.linalg.svd(F, full_matrices=False)
    Q = U[:, s > s[0] * 1e-12]
    Z = Q
    lower, upper = 0., 2 * np.sum(F**2)
    for _ in range(levels):
        V = W @ Q
        H = Q.T @ V
        B = Q.T @ F
        lower = max(lower, excess(B @ B.T - H))
        lam, E = np.linalg.eigh((H + H.T) / 2)
        ok = lam > 1e-11 * lam[-1]
        T = V @ (E[:, ok] / np.sqrt(lam[ok]))
        R = np.linalg.qr(np.column_stack([F, T]), mode='r')
        L, J = R[:, :F.shape[1]], R[:, F.shape[1]:]
        upper = min(upper, excess(L @ L.T - J @ J.T))
        yield lower, upper
        A = V[:, -Z.shape[1]:]
        for _ in range(2):
            A = A - Q @ (Q.T @ A)
        U, s, _ = np.linalg.svd(A, full_matrices=False)
        Z = U[:, s > 1.e-12 * lam[-1]]
        if Z.shape[1]:
            Q = np.column_stack([Q, Z])


def residual_bound(S, F, next_eig):
    degree = F @ F.sum(axis=0)
    if np.min(degree) <= 1.e-12:
        return np.nan
    Y = F / np.sqrt(degree[:, None])
    Q, s, _ = np.linalg.svd(Y, full_matrices=False)
    if s[-1]**2 <= 1.e-12:
        return np.nan
    T = S @ Q
    H = Q.T @ T
    sep = np.linalg.eigvalsh((H + H.T) / 2)[0] - next_eig
    return svdvals(T - Q @ H)[0] / sep if sep > 0. else np.nan


def one(row):
    seed = int(row.seed)
    if row.dataset == 'Synthetic':
        data = synthetic(int(row.N), 1. if row.N == 180 else 2.5, row.scale, seed)
    else:
        src = dict(Wine=load_wine, WDBC=load_breast_cancer, Digits=load_digits)[row.dataset]
        data = samples(src(), seed, 'random' if row['mode'] == 'random' else 'shift')
    xs, A, _, k, y = data
    F = factors(xs, A, row.sigma, k)[0]
    X = np.vstack(xs)
    W = K(X, X, row.sigma)
    S = graph(W)
    n = len(X)
    nxt = eigh(S, subset_by_index=(n-k-1, n-k-1), eigvals_only=True)[0]
    b = residual_bound(S, F, nxt)
    assert np.isnan(b) or row.llfa_sin <= b + 1e-7
    out = dict(dataset=row.dataset, mode=row['mode'], seed=seed, GX=row.GX,
               penalty=row.penalty, angle=row.llfa_sin, residual=b,
               valid_degree=int(row.llfa_mind > 1e-12))
    for j, (lo, hi) in enumerate(bracket(F, W), 1):
        assert lo <= row.penalty + 1e-7 and row.penalty <= hi + 1e-7
        out.update({f'lo{j}': lo, f'hi{j}': hi,
                    f'verdict{j}': int(hi < row.GX-1e-7) - int(lo > row.GX+1e-7)})
    return out


def main():
    syn = pd.read_csv('synthetic.csv')
    syn['dataset'] = 'Synthetic'
    syn['mode'] = syn.N.astype(str) + '_' + syn.scale.astype(str)
    data = pd.concat([pd.read_csv('real.csv'), pd.read_csv('paired.csv'), syn])
    out = pd.DataFrame([one(r) for _, r in data.iterrows()])
    out.to_csv('certificates.csv', index=False)
    out['useful'] = out.residual < 1.
    print(out.groupby(['dataset', 'mode'])[['verdict1','verdict2','verdict3','valid_degree','useful']].sum().to_string())
    print(out.groupby(['dataset', 'mode'])[['angle','residual']].median().to_string())
    for j in (1,2,3):
        print(pd.crosstab(out.GX > out.penalty, out[f'verdict{j}']))


if __name__ == '__main__':
    with threadpool_limits(1):
        main()
