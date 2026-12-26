"""Validate the archived rows and numerically test the new comparisons."""
import pandas as pd
import numpy as np
from pathlib import Path


def load(stem):
    return pd.read_csv(Path(__file__).with_name(stem+'.csv'))


def run():
    for name,n in [('certificates',120), ('validation',240)]:
        t = load(name)
        assert len(t)==n and not t.duplicated(['dataset','mode','seed']).any()
        assert (t.GX > 0).all()
        print(name,'favourable reconstructions',sum(t.GX > t.penalty))
        for j in [1,2]:
            lo,hi,v = t['lo'+str(j)],t['hi'+str(j)],t['verdict'+str(j)]
            assert (lo <= t.penalty + 1.e-7).all() and (t.penalty <= hi + 1.e-7).all()
            assert ((t.GX-t.penalty)*v >= 0.).all()
            np.testing.assert_array_equal(v, (hi<t.GX-1e-7).astype(int)-(lo>t.GX+1e-7).astype(int))
            if j==2:
                assert (lo >= t.lo1-1.e-8).all() and (hi <= t.hi1+1.e-8).all()
            print('step',j,'win, loss, unresolved',sum(v==1),sum(v==-1),sum(v==0))
        if name=='certificates':
            assert (t.angle <= t.residual.fillna(np.inf)+1.e-7).all()
        else:
            assert (t.cap>=t.dml_slots).all() and (t.cap>=t.post_slots).all()
            print(t.groupby(['dataset','mode'])[['base','pre','post','capped_post','dml','fed']].mean().round(5))
            assert set(t.seed)==set(range(100,120))
            z=t.pivot(index=['dataset','seed'],columns='mode',values='sigma')
            np.testing.assert_allclose(z.random,z.fixed,atol=1.e-12)
    g=load('guard')
    assert len(g)==240 and not g.duplicated(['dataset','mode','seed','bandwidth']).any()
    for part in (g,t):
        np.testing.assert_array_equal(part.alarm, (part.min_degree<=0)|(part.lmax>1.01))
        np.testing.assert_allclose(part.guarded,np.where(part.alarm,part.white,part.base))
    np.testing.assert_allclose(g.auto_clip,np.where(g.alarm,g['clip'],g.base))
    print(g.groupby(['dataset','mode','bandwidth'])[['neg','alarm','base','guarded','auto_clip']].mean().round(5))
    sw=load('sweep')
    assert len(sw)==240 and (sw.groupby(['dataset','seed']).n.nunique()==1).all()
    a=load('scaling')
    assert len(a)==30 and (a.slots==4*a.N+93*a.m).all()
    times=load('clock')
    for nm,k in [('post','capped_post'),('llfa','base')]:
        s=times[(times.calibrate==0)&(times.method==nm)].merge(
            t[t['mode']=='random'],on=['dataset','seed'],validate='one_to_one')
        assert len(s)==80
        np.testing.assert_allclose(s.ARI,s[k],atol=1.e-7)
    print('Verified spectral, reconstruction, budget, safeguard and timing comparisons.')


if __name__=='__main__':
    run()
