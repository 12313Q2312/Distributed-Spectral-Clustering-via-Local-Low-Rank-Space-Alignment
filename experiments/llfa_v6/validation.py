"""Out-of-seed experiments. No tuning on validation seeds or use of labels for decisions."""
from verify import (np, pd, K, top, graph, score, factors, solve, samples, polar, ari,
                    threadpool_limits, load_digits, load_wine, load_breast_cancer, KMeans)
from sklearn.datasets import load_iris
from scipy.spatial.distance import pdist
from certificates import bracket
from sensitivity import generate
from time import perf_counter


def grad(Z, X, C, sigma):
    P = C * K(Z, X, sigma)
    T = (C @ C.T) * K(Z, Z, sigma)
    return ((P.sum(1)-T.sum(1))[:,None]*Z - P @ X + T @ Z) / sigma**2


def objective(Z, X, C, sigma):
    return -np.sum(K(Z, X, sigma)*C) + 0.5*np.sum(K(Z, Z, sigma)*(C @ C.T))


def federation(xs, A, s, rounds=20):
    """FedSC reconstruction only, common dense normalized spectral readout.
    Qiao et al. (2023), equations 9-16, full participation, Q=1.
    Uses the final local C and the averaged dictionary after the last update.
    """
    Z = A.copy()
    for _ in range(rounds):
        H = K(Z, Z, s) + 0.01*np.eye(len(Z))
        local, coefs = [], []
        for x in xs:
            C = np.linalg.solve(H, K(Z, x, s))
            g = grad(Z, x, C, s)
            v = objective(Z, x, C, s)
            step = s**2 / len(x)
            for _ in range(30):
                if objective(Z-step*g, x, C, s) <= v-1e-4*step*np.sum(g*g):
                    break
                step *= .5
            else:
                step = 0.
            local.append(Z-step*g)
            coefs.append(C)
        Z = np.mean(local, axis=0)
    lam, U = top(K(Z, Z, s), len(Z))
    return np.vstack([c.T for c in coefs]) @ (U*np.sqrt(np.maximum(lam, 0.)))


def dml(xs, c, s, k, y, seed):
    centers, rowidx = [], []
    for j,x in enumerate(xs):
        km = KMeans(n_clusters=c, n_init=3, random_state=seed+j).fit(x)
        centers.append(km.cluster_centers_)
        rowidx.append(km.labels_+c*j)
    Z = np.vstack(centers)
    U = top(graph(K(Z,Z,s)), k)[1]
    U /= np.maximum(np.linalg.norm(U,axis=1,keepdims=True),1e-12)
    p = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(U)
    return ari(y,p[np.concatenate(rowidx)])


def post(xs, A, s, k):
    # Identical anchor map on every worker. Eigenvalue cutoff is the same as in verify.py.
    lam, V = top(K(A,A,s),len(A))
    ok = lam > 1e-10*lam[0]
    assert ok.sum() >= k
    Z = [K(x,A,s)@(V[:,ok]/np.sqrt(lam[ok])) for x in xs]
    B = top(sum(z.T@z for z in Z), k)[1]
    return np.vstack([z@B for z in Z])


def budgets(n, d, k, m, a):
    # Scalar slots up to final label delivery. The standardization and bandwidth are shared.
    cap = (n+m*a)*k + m*a*d
    def post_cost(b):
        return n*k + m*(b*d + b*(b+1)//2 + b*k)
    b = max(t for t in range(k, a+1) if post_cost(t) <= cap)
    c = cap//(m*(d+1))
    return dict(cap=cap, b=b, post_slots=post_cost(b), c=c, dml_slots=m*c*(d+1),
                fed_slots=40*m*a*d + n*a)


def guarded(F, y, k, seed):
    U,d,l = solve(F,k)
    alarm = int(d <= 0 or l > 1.01)
    base = score(U,y,k,seed)
    white = score(np.linalg.svd(F,full_matrices=False)[0][:,:k],y,k,seed)
    return dict(base=base, alarm=alarm, neg=int(d<=0), white=white,
                guarded=white if alarm else base, min_degree=d, lmax=l)


def compare(name, data, seed, mode):
    xs,A,s,k,y = samples(data,seed,'random' if mode=='random' else 'shift')
    if mode=='fixed':
        s = samples(data,seed,'random')[2]
    cfg = budgets(len(y),A.shape[1],k,len(xs),len(A))
    F,sign,Z,after,b,pp,hh,_,_ = factors(xs,A,s,k)
    metrics = guarded(F,y,k,seed)
    X = np.vstack(xs)
    W = K(X,X,s)
    pre = Z[:,:k]
    GX = np.sum(F*F)-np.sum(pre*pre)
    eig = np.linalg.eigvalsh(F@F.T-W)
    P = 2*np.maximum(eig,0.).sum()
    assert abs(P-GX-(np.abs(eig).sum()-np.trace(W)+np.sum(pre*pre))) < 1.e-7
    info = {}
    for j,(lo,hi) in enumerate(bracket(F,W,2),1):
        assert lo <= P+1.e-7 and P <= hi+1.e-7
        info.update({f'lo{j}':lo, f'hi{j}':hi,
                     f'verdict{j}':int(hi < GX-1.e-7)-int(lo > GX+1.e-7)})
    def evaluate(f):
        return score(solve(f,k)[0],y,k,seed)
    lam,V = top(K(A,A,s),k)
    T = V*np.sqrt(lam)
    anchor = np.vstack([p@polar(h.T@T) for p,h in zip(pp,hh)])
    fed = federation(xs,A,s)
    # Reproducible prefix independent of the order of original dataset rows.
    perm = np.random.default_rng(seed+71000).permutation(len(A))
    small = post(xs,A[perm[:cfg['b']]],s,k)
    return dict(dataset=name, seed=seed, mode=mode, sigma=s, GX=GX, penalty=P, **info,
                **metrics, **cfg, anchor=evaluate(anchor), sign=evaluate(sign),
                pre=evaluate(pre), post=evaluate(after), full=evaluate(Z), capped_post=evaluate(small),
                dml=dml(xs,cfg['c'],s,k,y,seed),fed=evaluate(fed))


def main():
    groups = [('Wine',load_wine()), ('WDBC',load_breast_cancer()), ('Digits',load_digits()),
              ('Iris',load_iris())]
    rows = []
    for name,data in groups:
        for seed in range(100,120):
            for mode in ('random','shift','fixed'):
                rows.append(compare(name,data,seed,mode))
        t = pd.DataFrame(rows)
        print(t[t.dataset==name].groupby('mode')[['base','pre','post','fed','capped_post','dml']].mean(),flush=True)
        t.to_csv('validation.csv',index=False)


def safeguard():
    rows = []
    for ds in ['Synthetic','Breast Cancer']:
        for seed in range(100,120):
            for mode in ['IID','Moderate','Severe']:
                xs,A,k,y,s,rms = generate(ds,seed,mode)
                for label,h in [('local',s),('rms',rms)]:
                    F = factors(xs,A,h,k)[0]
                    metrics = guarded(F,y,k,seed)
                    clip = score(top(graph(np.maximum(F@F.T,0.)),k)[1],y,k,seed)
                    rows.append(dict(dataset=ds, seed=seed, mode=mode, bandwidth=label,
                                     **metrics, clip=clip, auto_clip=clip if metrics['alarm'] else metrics['base']))
    t = pd.DataFrame(rows)
    t.to_csv('guard.csv',index=False)
    print(t.groupby(['dataset','mode','bandwidth'])[['base','neg','alarm','white','guarded','auto_clip','clip']].mean().round(4))


if __name__ == '__main__':
    with threadpool_limits(1):
        main()
        safeguard()
