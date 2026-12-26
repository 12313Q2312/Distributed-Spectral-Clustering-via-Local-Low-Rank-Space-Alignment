"""A common communication ceiling, time calibration and controlled local scaling."""
from validation import (np,pd,K,top,score,solve,samples,polar,post,budgets,dml,
                        threadpool_limits,load_digits,load_wine,load_breast_cancer,load_iris)
from scipy.spatial.distance import pdist
from time import perf_counter
from tracemalloc import start, stop, get_traced_memory


def worker(x,A,s,k):
    z = np.vstack([x,A])
    lam,U = top(K(z,z,s),k)
    return U*np.sqrt(lam)


def assemble(aug, a):
    b = int(np.argmax(list(map(len,aug))))
    return np.vstack([v[:-a] if i == b else v[:-a]@polar(v[-a:].T@aug[b][-a:])
                      for i,v in enumerate(aug)])


def spectral(F,y,k,seed):
    return score(solve(F,k)[0],y,k,seed)


def llfa(xs,A,s,k,y,seed):
    return spectral(assemble([worker(x,A,s,k) for x in xs],len(A)),y,k,seed)


def time_call(fn):
    tick = perf_counter()
    ans = fn()
    return ans, 1e3*(perf_counter()-tick)


def measured(ds,src,seed,train):
    xs,A,s,k,y = samples(src,seed,'random')
    cfg = budgets(len(y),A.shape[1],k,len(xs),len(A))
    sub = A[np.random.default_rng(seed+71000).permutation(len(A))[:cfg['b']]]
    tasks = {'llfa':lambda:llfa(xs,A,s,k,y,seed),
             'post':lambda:spectral(post(xs,sub,s,k),y,k,seed)}
    for c in sorted(set([1, max(1,cfg['c']//4), max(1,cfg['c']//2), cfg['c']])):
        if c*len(xs) < k: continue
        tasks['dml'+str(c)] = lambda c=c:dml(xs,c,s,k,y,seed)
    rows=[]
    for name in np.random.default_rng(300+seed).permutation(list(tasks)):
        val,t = time_call(tasks[name])
        rows.append(dict(dataset=ds,seed=seed,calibrate=train,method=name,ms=t,ARI=val))
    return rows


def clock():
    rows=[]
    measured('warmup',load_wine(),11,1)
    for name,src in [('Wine',load_wine()),('WDBC',load_breast_cancer()),
                     ('Digits',load_digits()),('Iris',load_iris())]:
        for seed in [*range(40,45),*range(100,120)]:
            rows += measured(name,src,seed,int(seed<100))
    tab=pd.DataFrame(rows)
    tab.to_csv('clock.csv',index=False)
    for name,t in tab.groupby('dataset'):
        calib=t.query('calibrate==1').groupby('method').ms.median()
        print(name,calib.round(2).to_dict())
        print(t.query('calibrate==0').groupby('method').agg({'ms':'median','ARI':'mean'}))


def sweep():
    rows=[]
    for name,src in [('Wine',load_wine()),('WDBC',load_breast_cancer()),
                     ('Digits',load_digits()),('Iris',load_iris())]:
        for seed in range(100,120):
            xs,A,s,k,y = samples(src,seed,'random',anchor_mult=4)
            A = A[np.random.default_rng(seed+73000).permutation(len(A))]
            for mult in (1,2,4):
                a=mult*k
                rows.append(dict(dataset=name,seed=seed,mult=mult,n=len(y),
                        base=llfa(xs,A[:a],s,k,y,seed),
                        post=spectral(post(xs,A[:a],s,k),y,k,seed)))
    tab=pd.DataFrame(rows)
    tab.to_csv('sweep.csv',index=False)
    print(tab.groupby(['dataset','mult'])[['n','base','post']].mean())


def tracked(fn):
    start()
    val = fn()
    mib = get_traced_memory()[1]/2**20
    stop()
    return val,mib


def scaling():
    rows=[]
    for family in ('strong','weak'):
        for m in (2,4,8):
            n=1600//m if family=='strong' else 200
            for seed in range(5):
                rng=np.random.default_rng(9100+seed)
                k,a,d=3,6,12
                A=rng.normal(size=(a,d))
                y=rng.integers(k,size=m*n)
                X=rng.normal(size=(n*m,d)) + (y[:,None]-1)*.75
                xs=np.split(X,m)
                s=np.mean([pdist(x).mean() for x in xs])
                local=[tracked(lambda:worker(x,A,s,k)) for x in xs]
                aug=[u for u,t in local]
                def server():
                    return spectral(assemble(aug,a),y,k,seed)
                acc,peak=tracked(server)
                wt = [time_call(lambda:worker(x,A,s,k))[1] for x in xs]
                _,st = time_call(server)
                up = (n*m + m*a)*k + 2*m
                down = m*a*d + m + m*n
                rows.append(dict(family=family,m=m,n=n,N=n*m,seed=seed,ari=acc,
                            worker_MiB=max(t for u,t in local),server_MiB=peak,
                            ms=max(wt)+st,slots=up+down))
    tab=pd.DataFrame(rows)
    tab.to_csv('scaling.csv',index=False)
    print(tab.groupby(['family','m']).median().round(3).to_string())


if __name__=='__main__':
    with threadpool_limits(1):
        clock()
        scaling()
        sweep()
