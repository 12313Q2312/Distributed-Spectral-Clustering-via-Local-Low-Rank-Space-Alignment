"""WDBC fixed-bandwidth ablation. All oracle quantities are computed offline."""
from verify import *
def fixed_test():
    rows=[]
    for seed in range(10):
        data=load_breast_cancer()
        base=samples(data,seed,'random')
        for mode in ['random','shift']:
            xs,A,_,k,y=samples(data,seed,mode)
            s=base[2]
            X=np.vstack(xs)
            F,sign,Z,post,b,pp,hh,qs,coeff=factors(xs,A,s,k)
            W=K(X,X,s)
            lam,T=top(W,k)
            T=T*np.sqrt(lam)
            target=top(graph(W),k)[1]
            # Global K-rank reconstruction (before degree normalization), matched factor rotation.
            slices=np.split(T,np.cumsum(list(map(len,xs)))[:-1])
            oracle=np.vstack([p@polar(p.T@t) for p,t in zip(pp,slices)])
            row=dict(seed=seed,mode=mode,sigma=s,central=score(target,y,k,seed))
            for name,f in [('llfa',F),('oracle',oracle),('trunc',T),('sign',sign),('pre',Z[:,:k]),('full',Z),('post',post)]:
                M,d,l=solve(f,k)
                row[name]=score(M,y,k,seed)
                row[name+'_sin']=np.sin(subspace_angles(target,M)[0])
                row[name+'_neg']=int(d<=0)
                row[name+'_alarm']=int(d<=0 or l>1.01)
                row[name+'_rel_degree']=norm(f@f.sum(0)-W.sum(1))/norm(W.sum(1))
            # Offline substitution of exact D with unchanged F.
            Y=F/np.sqrt(W.sum(1))[:,None]
            M=svd(Y,full_matrices=False)[0][:,:k]
            row['trueD']=score(M,y,k,seed)
            row['trueD_sin']=np.sin(subspace_angles(target,M)[0])
            u,v=top(F.T@F,k)
            row['white']=score((F@v)/np.sqrt(u),y,k,seed)
            rows.append(row)
    df=pd.DataFrame(rows)
    df.to_csv('fixed.csv',index=False)
    print(df.groupby('mode').mean().T.to_string())
    print(df.query('mode=="shift"')[['seed','central','llfa','oracle','trunc','pre','post','trueD','white','llfa_sin']].to_string())
if __name__=='__main__':
    with threadpool_limits(1):
        fixed_test()
