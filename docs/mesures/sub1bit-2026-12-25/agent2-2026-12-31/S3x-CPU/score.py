"""Lecture des 56 permutations et des 8 montées par graine."""
import pathlib,sys
import numpy as np
from scipy.stats import rankdata
def corr(a,b):
    if np.ptp(a)==0 or np.ptp(b)==0: return np.nan
    return np.corrcoef(rankdata(a),rankdata(b))[0,1]
def main(folder):
    data={s:np.genfromtxt(folder/(s+'.csv'),names=True,delimiter=',',dtype=None,encoding='utf-8') for s in ['groups','swaps']}
    rng=np.random.default_rng(20261231)
    for mode in ['round','float']:
        s,g=[data[name][data[name]['mode']==mode] for name in ['swaps','groups']]
        seeds=np.unique(s['seed']);n=len(seeds);print('\n',mode,n,'networks')
        assert len(s)==56*n and len(g)==8*n and (n>0)
        assert np.isfinite(s['actual']).all()
        def mat(key):
            return np.stack([s[key][s['seed']==seed] for seed in seeds])
        def gm(key):
            return np.stack([g[key][g['seed']==seed] for seed in seeds])
        def rho(x,y):return np.array([corr(a,b) for a,b in zip(x,y)])
        b=rng.integers(0,n,(20000,n))
        def summary(x,func=np.mean):
            return '%.6f [%.6f, %.6f]'%(func(x),*np.quantile(func(x[b],axis=1),[.025,.975]))
        y=mat('actual'); base=mat('reference')[:,0]
        np.testing.assert_allclose(mat('reference'),np.tile(base[:,None],(1,56)))
        low=np.minimum(y.min(1),0)
        print('Avg baseline KL',summary(base),'avg oracle gain',summary(-low))
        print('median rank full restore vs refit next',summary(rho(gm('restore_price'),gm('single_rebuilt_gain')),np.median))
        print('median rank derivative vs refit next',summary(rho(gm('slope'),gm('single_rebuilt_gain')),np.median))
        print('median rank ridge vs refit next',summary(rho(gm('ridge_up'),gm('single_rebuilt_gain')),np.median))
        print('negative restore',int((gm('restore_price')<0).sum()))
        rhoS={}; gains={}
        for name in ['S1','S2','S4','fixed','orig','ridge','ridge_add']:
            x=mat(name)
            rhoS[name]=rho(x,y)
            best=np.argmin(np.column_stack([np.zeros(n),x]),axis=1)
            val=np.column_stack([np.zeros(n),y])[np.arange(n),best]
            gains[name]=-val
            print(name,'median rho',summary(rhoS[name],np.median),
                  'mean regret',summary(val-low),'mean gain',round(-val.mean(),6),
                  'positive/abstain/negative',sum(val<0),sum(best==0),sum(val>0))
        for a,bm in [('ridge','fixed'),('ridge','orig'),('ridge','S2'),('ridge','S4'),('ridge','ridge_add'),('S2','S4')]:
            diff=gains[a]-gains[bm]
            print(a,'minus',bm,'delta gain',summary(diff),'wins/draw/loss',sum(diff>0),sum(diff==0),sum(diff<0),'median delta rho',summary(rhoS[a]-rhoS[bm],np.median))
if __name__=='__main__':main(pathlib.Path(sys.argv[1] if len(sys.argv)>1 else 'run'))
