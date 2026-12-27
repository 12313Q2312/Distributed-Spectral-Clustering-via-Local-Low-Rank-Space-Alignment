"""New paired sensitivity study. Use each random split's bandwidth after the shift."""
from verify import (audit,samples,threadpool_limits,load_wine,load_breast_cancer,load_digits,pd)
if __name__=='__main__':
    rows=[]
    with threadpool_limits(1):
        for name,data in [('Wine',load_wine()),('WDBC',load_breast_cancer()),('Digits',load_digits())]:
            for seed in range(10):
                s=samples(data,seed,'random')[2]
                xs,A,_,k,y=samples(data,seed,'shift')
                row=audit((xs,A,s,k,y),seed)
                rows.append(dict(dataset=name,mode='shift_fixed',**row))
            print(name, pd.DataFrame(rows[-10:])[['sigma','GX','penalty','delta_nuc','eq26_win','eq35_pass','llfa','pre','post','llfa_sin']].mean(),flush=True)
    pd.DataFrame(rows).to_csv('paired.csv',index=False)
