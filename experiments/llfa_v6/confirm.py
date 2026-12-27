"""Compare the reimplementation with selected archived output columns (included)."""
from pathlib import Path
import numpy as np
import pandas as pd
def read(name):
    return pd.read_csv(Path(__file__).with_name(name+'.csv'))
r,s,d=map(read,('real','synthetic','archive_bounds'))
assert len(r)==60 and len(s)==len(d)==30
for a,b in [('Bker','Bker'),('delta_op','delta'),('llfa_sin','sinTheta_2'),('gap','gap')]:
    np.testing.assert_allclose(s[a],d[b],rtol=1e-7,atol=1e-7)
for col in ('xi','xi_prop'):
    print(col,'passed:',(d[col]<d.gap/2).sum(),'/ 30')
m=read('archive_main')
for (ds,mode),g in r.groupby(['dataset','mode'],sort=False):
    tag='breast_cancer' if ds=='WDBC' else ds.lower()
    y=m[(m.dataset==tag)&(m.partition==('random' if mode=='random' else 'feature_shift'))]
    for col,key in [('llfa','LLSA(版本B'),('pre','Nyström(同秩'),('full','Nyström(全锚秩')]:
        expected=y.loc[y.method.str.startswith(key),'ARI_mean'].item()
        np.testing.assert_allclose(g[col].mean(),expected,atol=1.e-7,rtol=0.)
    print(ds,mode,'matched, mean ARIs:',g[['llfa','sign','pre','full','post']].mean().round(6).to_dict())
print('Nuclear wins by mode:',r.groupby('mode')['eq26_win'].sum().to_dict(),
      'synthetic',s.eq26_win.sum(),'Eq.35 passes',r.eq35_pass.sum()+s.eq35_pass.sum())
x=read('sensitivity')
a=read('archive_shift')
for bw in ['local','inv']:
    t=x[x.bandwidth==bw].merge(a,on=['dataset','partition','seed'],validate='one_to_one')
    assert len(t)==60
    np.testing.assert_allclose(t.eps12,t['llsa_'+bw],atol=1e-7,rtol=0)
    assert (t.alarm==t['alarm_'+bw]).all()
print('Matched 120 LLFA ARIs and 120 alarms for Table 13.')
print(x.groupby(['dataset','partition','bandwidth'])[['eps12','eps9','eps6','eps3','white','clip']].mean().round(5).to_string())
print('WDBC fixed bandwidth:', read('fixed').groupby('mode')[['central','llfa','llfa_sin','trueD','trunc','llfa_alarm']].mean().round(6).to_string())
print('Anchor reference:',read('anchor_ref').groupby(['dataset','mode'])[['llfa','anchor_ref']].mean().round(6).to_string())
a=read('archive_ablation')
print('B vs NoAlign', (a.Full_LLSA_B>a.NoAlign_LLSA_B_ARI).sum(),'/ 40')
print('B vs plain whitening W/T/L:', [(a.paired_delta>1e-12).sum(),(a.paired_delta.abs()<=1.e-12).sum(),(a.paired_delta<-1.e-12).sum()])
print('MNIST archive:',read('archive_mnist').groupby('method')[['ARI','ACC','NMI','peak_MB','parallel_s']].mean().round(5).to_string())
d=read('paired')
assert len(d)==30 and not d.duplicated(['dataset','seed']).any()
b=r.query("mode=='random'").merge(d,on=['dataset','seed'],validate='one_to_one')
assert len(b)==30
np.testing.assert_allclose(b.sigma_x,b.sigma_y,rtol=1.e-12)
np.testing.assert_allclose(b.pre_sin_x,b.pre_sin_y,atol=1.e-7,rtol=0)
for z in (r.query("mode=='random'"),r.query("mode=='shift'"),d,s):
    np.testing.assert_allclose(z.penalty-z.GX,z.delta_nuc,atol=1.e-7)
    print('n =',len(z),'positive gains, nuclear wins, Eq35 passes:',
        int((z.GX>0).sum()),int(z.eq26_win.sum()),int(z.eq35_pass.sum()))
    print('ARI wins over pre, post, sign:',*[int((z.llfa>z[key]+1.e-8).sum()) for key in ('pre','post','sign')])
print('Fixed shift per data set:')
print(d.groupby('dataset')[['sigma','delta_nuc','llfa','pre','post','llfa_sin','pre_sin']].mean().round(6).to_string())
print('Paired review checks completed.')
