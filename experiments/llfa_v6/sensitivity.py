"""Additional checks for paper Table 13 and a shared anchor-only reference."""
from verify import *
def generate(name,seed,level):
    if name=='Synthetic':
        rng=np.random.default_rng(seed+2026)
        def draw():
            return np.vstack([u+rng.standard_normal((n,6)) for u in (-2.,0.,2.)])
        n=300
        perm=rng.permutation
        X=draw()
        p=perm(900)
        X=X[p]
        y=np.repeat(np.arange(3),300)[p]
        n=100
        pool=draw()[perm(300)]
        A=pool[rng.choice(300,6,replace=False)]
        k,scale=3,.5
        rng=np.random.default_rng(seed)
    else:
        X,y=load_breast_cancer(return_X_y=True)
        rng=np.random.default_rng(seed)
        ix=np.sort(rng.choice(len(y),4,replace=False))
        A=X[ix]
        X,y=np.delete(X,ix,axis=0),np.delete(y,ix)
        k,scale=2,1.
    if level=='IID':
        order=rng.permutation(len(y))
    else:
        Z=(X-X.mean(0))/X.std(0)
        pc=Z@svd(Z,full_matrices=False)[2][0]
        if pc[np.argmax(abs(pc))]<0:pc*=-1
        order=np.argsort((pc-pc.mean())/pc.std()+(1. if level=='Moderate' else .35)*rng.standard_normal(len(pc)))
    groups=[np.sort(i) for i in np.split(order,5)]
    xs=[X[i] for i in groups]
    mu=sum(x.sum(0) for x in xs)/len(y)
    sd=np.sqrt(sum((x*x).sum(0) for x in xs)/len(y)-mu*mu)
    xs=[(x-mu)/sd for x in xs]
    A=(A-mu)/sd
    local=scale*sum(len(x)*pdist(x).mean() for x in xs)/len(y)
    inv=scale*np.sqrt(2*len(mu))
    return xs,A,k,y[np.concatenate(groups)],local,inv
def check():
    rows=[]
    for name in ('Synthetic','Breast Cancer'):
        for mode in ('IID','Moderate','Severe'):
            for seed in range(10):
                xs,A,k,y,local,inv=generate(name,seed,mode)
                for bw,s in [('local',local),('inv',inv)]:
                    F,*_=factors(xs,A,s,k)
                    row=dict(dataset=name,partition=mode,seed=seed,bandwidth=bw,sigma=s)
                    for power in [12,9,6,3]:
                        U,d,l=solve(F,k,eps=10.**(-power))
                        row['eps'+str(power)]=score(U,y,k,seed)
                        if power==12:row.update(min_d=d,lam=l,alarm=int(d<=0 or l>1.01))
                    row['white']=score(svd(F,full_matrices=False)[0],y,k,seed)
                    row['clip']=score(top(graph(np.maximum(F@F.T,0)),k)[1],y,k,seed)
                    rows.append(row)
    d=pd.DataFrame(rows)
    d.to_csv('sensitivity.csv',index=False)
    print(d.groupby(['dataset','partition','bandwidth'],sort=False)[['alarm','eps12','eps9','eps6','eps3','white','clip']].mean().to_string())
def anchor():
    rows=[]
    for name,data in [('Wine',load_wine()),('WDBC',load_breast_cancer()),('Digits',load_digits())]:
        for mode in ['random','shift']:
            for seed in range(10):
                xs,A,s,k,y=samples(data,seed,mode)
                F,_,_,_,b,pp,hh,qs,_=factors(xs,A,s,k)
                lam,U=top(K(A,A,s),k)
                H=U*np.sqrt(lam)
                Fa=np.vstack([p@polar(h.T@H) for h,p in zip(hh,pp)])
                R,d,l=solve(Fa,k)
                rows.append(dict(dataset=name,mode=mode,seed=seed,llfa=score(solve(F,k)[0],y,k,seed),
                                 anchor_ref=score(R,y,k,seed),alarm=int(d<=0 or l>1.01)))
    df=pd.DataFrame(rows)
    df.to_csv('anchor_ref.csv',index=False)
    print(df.groupby(['dataset','mode']).mean().to_string())
if __name__=='__main__':
    with threadpool_limits(1):
        check()
        anchor()
