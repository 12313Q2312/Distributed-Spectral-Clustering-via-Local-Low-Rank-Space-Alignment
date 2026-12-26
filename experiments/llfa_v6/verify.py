"""Standalone spot checks on LLFA v5. No remote data or repository code needed.
Run python verify.py from this directory. Outputs are regenerated locally.
This is independent review code, not the manuscript implementation.
"""
import os
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import numpy as np
import scipy
import sklearn
from scipy.spatial.distance import cdist,pdist
from scipy.linalg import eigh,subspace_angles
from sklearn.datasets import load_wine, load_breast_cancer, load_digits
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.cluster import KMeans
import pandas as pd
from threadpoolctl import threadpool_limits
from numpy.linalg import norm, eigvalsh, svd
def K(x,y,s):
    return np.exp(-cdist(x,y,'sqeuclidean')/(2*s*s))
def top(M,k):
    lam,V=np.linalg.eigh((M+M.T)*.5)
    return lam[::-1][:k],V[:,::-1][:,:k]
def solve(F,k,eps=1.e-12):
    """eps applies to degrees only. The eigenvalue floor remains at 1e-12."""
    d=F@F.sum(0)
    Y=F/np.sqrt(np.maximum(d,eps))[:,None]
    lam,V=top(Y.T@Y,k)
    return (Y@V)/np.sqrt(np.maximum(lam,1.e-12)),d.min(),lam[0]
def score(U,y,k,seed):
    U=U/np.maximum(norm(U,axis=1,keepdims=True),1e-12)
    pred=KMeans(n_clusters=k,n_init=20,random_state=seed).fit_predict(U)
    return ari(y,pred)
def polar(H):
    u,s,vt=svd(H,full_matrices=False)
    return u@vt
def graph(W):
    d=W.sum(1)
    return W/np.sqrt(np.outer(d,d))
def samples(data,seed,mode,anchor_mult=2):
    X,y=data.data,data.target
    k=len(np.unique(y))
    rng=np.random.default_rng(seed)
    anchor=np.sort(rng.choice(len(y),anchor_mult*k,replace=False))
    A=X[anchor]
    X,y=np.delete(X,anchor,axis=0),np.delete(y,anchor)
    if mode=='random':
        order=rng.permutation(len(y))
    else:
        X0=(X-X.mean(0))/np.where(X.std(0)>0,X.std(0),1.)
        pc=X0@svd(X0,full_matrices=False)[2][0]
        if pc[np.argmax(abs(pc))]<0: pc*=-1
        order=np.argsort((pc-pc.mean())/pc.std()+.35*rng.standard_normal(len(pc)))
    sizes=np.full(5,len(y)//5)
    sizes[np.argsort(-np.ones(5))[:len(y)%5]]+=1
    sets=[np.sort(ii) for ii in np.split(order,np.cumsum(sizes)[:-1])]
    xs=[X[ii] for ii in sets]
    if X.shape[1]==64:
        A=A/16
        xs=[x/16 for x in xs]
    else:
        mu=sum(x.sum(0) for x in xs)/len(y)
        sd=np.sqrt(sum((x*x).sum(0) for x in xs)/len(y)-mu*mu)
        sd[sd==0]=1.
        xs=[(x-mu)/sd for x in xs]
        A=(A-mu)/sd
    s=sum(len(x)*pdist(x).mean() for x in xs)/len(y)
    return xs,A,s,k,y[np.concatenate(sets)]
def synthetic(n,std,scale,seed):
    rng=np.random.default_rng(2026+seed)
    centers=[]
    while len(centers)<3:
        x=rng.uniform(-10,10,2)
        if all(norm(x-c)>=6 for c in centers): centers.append(x)
    def draw(n):
        h=np.full(3,n//3)
        h[:n%3]+=1
        x=np.vstack([c+std*rng.standard_normal((nn,2)) for nn,c in zip(h,centers)])
        p=rng.permutation(n)
        return x[p],np.repeat(np.arange(3),h)[p]
    X,y=draw(n)
    pool,_=draw(300 if n==180 else 400)
    sets=[np.sort(i) for i in np.split(rng.permutation(n),2)]
    A=pool[rng.choice(len(pool),6,replace=False)]
    xs=[X[i] for i in sets]
    s=scale*np.mean([pdist(x).mean() for x in xs])
    return xs,A,s,3,y[np.concatenate(sets)]
def factors(xs,A,s,k):
    pp=[]
    hh=[]
    coeff=[]
    for x in xs:
        z=np.vstack((x,A))
        lam,U=top(K(z,z,s),k)
        D=U*np.sqrt(lam)
        pp.append(D[:len(x)])
        hh.append(D[len(x):])
        coeff.append(U/np.sqrt(lam))
    b=int(np.argmax(list(map(len,xs))))
    qs=[polar(h.T@hh[b]) if i!=b else np.eye(k) for i,h in enumerate(hh)]
    F=np.vstack([p@q for p,q in zip(pp,qs)])
    signs=[np.where(np.diag(h.T@hh[b])>=0,1.,-1.) for h in hh]
    sign=np.vstack([p*v for p,v in zip(pp,signs)])
    X=np.vstack(xs)
    lam,V=top(K(A,A,s),len(A))
    valid=lam>1e-10*lam[0]
    Z=K(X,A,s)@(V[:,valid]/np.sqrt(lam[valid]))
    assert Z.shape[1]>=k
    post=Z@top(Z.T@Z,k)[1]
    return F,sign,Z,post,b,pp,hh,qs,coeff
def audit(raw,seed,full=True):
    xs,A,s,k,y=raw
    X=np.vstack(xs)
    F,sign,Z,post,b,pp,hh,qs,coeff=factors(xs,A,s,k)
    pre=Z[:,:k]
    row=dict(seed=seed,sigma=s,n=len(y),k=k,n_unique=len(np.unique(np.vstack((X,A)),axis=0)),full_rank=Z.shape[1])
    W=K(X,X,s)
    S=graph(W)
    ls,V=eigh(S,subset_by_index=(len(y)-k-1,len(y)-1))
    U=V[:,::-1][:,:k]
    row.update(central=score(U,y,k,seed),gap=ls[1]-ls[0])
    for name,f in [('llfa',F),('sign',sign),('pre',pre),('full',Z),('post',post)]:
        M,d,l=solve(f,k)
        row[name]=score(M,y,k,seed)
        row[name+'_sin']=np.sin(subspace_angles(U,M)[0])
        row[name+'_alarm']=int(d<=0 or l>1.01)
        row[name+'_mind']=d
    row['GX']=norm(F,'fro')**2-norm(pre,'fro')**2
    # Extra sufficient test: 2 tr[(FF^T-ZZ^T)_+] bounds the true penalty.
    R=np.linalg.qr(np.column_stack([F,Z]),mode='r')
    aux=R[:,:k]@R[:,:k].T-R[:,k:]@R[:,k:].T
    row['aux_penalty']=2*np.maximum(eigvalsh(aux),0).sum()
    if full:
        eig=eigvalsh(F@F.T-W)
        row['penalty']=2*np.maximum(eig,0).sum()
        row['delta_nuc']=abs(eig).sum()-(np.trace(W)-norm(pre,'fro')**2)
        row['delta_op']=abs(eig).max()
        assert abs(row['delta_nuc']-row['penalty']+row['GX'])<1.e-7
        assert row['penalty']<row['aux_penalty']+1.e-7
        # Recover F* offline with cross-worker kernel evaluations.
        B=hh[b]
        beta=svd(B,compute_uv=False)[-1]
        target=K(X,np.vstack((xs[b],A)),s)@coeff[b]
        etas=[]
        for i,(x,p,h,q,t) in enumerate(zip(xs,pp,hh,qs,np.split(target,np.cumsum(list(map(len,xs)))[:-1]))):
            if i==b: continue
            C=K(x,A,s)
            e=norm(h@q-B,2)
            tau=norm(p@h.T-C,2)
            h0=norm(C-t@B.T,2)
            etas.append((norm(p,2)*e+tau+h0)/beta)
        eta=norm(etas)
        a=np.sqrt(k)*eta
        row['eq35_rhs']=2*(2*norm(target,'fro')+a)*a
        row['Bker']=abs(eigvalsh(W-target@target.T)).max()+(2*norm(target,2)+eta)*eta
        row['eq35_pass']=int(row['GX']>row['eq35_rhs'])
        row['eq26_win']=int(row['delta_nuc']<-1e-8)
        row['aux_pass']=int(row['GX']>row['aux_penalty']+1.e-8)
        assert row['delta_op']<=row['Bker']+1e-7
        assert row['penalty']<=row['eq35_rhs']+1e-7
    return row
def example():
    A=np.array([[.75,0,0],[-.75,0,0]])
    case=[]
    for s in [1.,1.5]:
        for t,trans in enumerate([[0.,-1.,0.],[0.,.6,.8]],1):
            xs=[A+[0.,1.,0.],A+trans]
            W=K(np.vstack(xs),np.vstack(xs),s)
            F,_,Z,_,_,pp,hh,qs,_=factors(xs,A,s,2)
            est=F@F.T
            base=Z@Z.T
            U=top(graph(W),2)[1]
            Ue=top(graph(est),2)[1]
            case.append(dict(sigma=s,instance=t,anchor_error=norm(hh[1]@qs[1]-hh[0]),
                GX=np.trace(est-base),delta_nuc=norm(est-W,'nuc')-norm(base-W,'nuc'),
                sin_angle=np.sin(subspace_angles(U,Ue)[0]),normalized_diff=norm(graph(est)-graph(base))))
    pd.DataFrame(case).to_csv('example.csv',index=False)
    print(pd.DataFrame(case).to_string(index=False))
def main():
    print(np.__version__,scipy.__version__,sklearn.__version__,pd.__version__)
    example()
    rows=[]
    for name,data in [('Wine',load_wine()),('WDBC',load_breast_cancer()),('Digits',load_digits())]:
        for mode in ['random','shift']:
            for seed in range(10):
                rows.append(dict(dataset=name,mode=mode,**audit(samples(data,seed,mode),seed,True)))
            print(name,mode,pd.DataFrame(rows[-10:]).mean(numeric_only=True).round(5).to_dict(),flush=True)
            pd.DataFrame(rows).to_csv('real.csv',index=False)
    rows=[]
    for n,std,scale in [(180,1.,1.),(180,1.,.5),(450,2.5,.5)]:
        for seed in range(10):
            rows.append(dict(N=n,scale=scale,**audit(synthetic(n,std,scale,seed),seed)))
        print(n,scale,pd.DataFrame(rows[-10:]).mean(numeric_only=True).round(5).to_dict(),flush=True)
    pd.DataFrame(rows).to_csv('synthetic.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(1):
        main()
