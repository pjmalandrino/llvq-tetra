import sys,pathlib
from score import corr,np
def read(folder):
    dat=np.genfromtxt(folder/'swaps.csv',names=True,delimiter=',',dtype=None,encoding='utf-8')
    ids=np.unique(dat['seed'])
    n=len(ids)
    assert len(dat)==n*56 and n>0
    def x(key):
        return np.stack([dat[key][dat['seed']==s] for s in ids])
    y=x('actual')
    floor=np.minimum(y.min(1),0)
    rng=np.random.default_rng(20261231)
    boot=rng.integers(n,size=(20000,n))
    def report(x,fn=np.mean):return '%.6f [%.6f, %.6f]'%(fn(x),*np.quantile(fn(x[boot],axis=1),[.025,.975]))
    print('n',n,'ref',report(x('reference')[:,0]),'oracle gain',report(-floor))
    ranks={};gains={}
    for k in dat.dtype.names[5:]:
        p=x(k)
        assert np.isfinite(p).all()
        ranks[k]=np.array([corr(a,b) for a,b in zip(p,y)])
        take=np.argmin(np.column_stack([np.zeros(n),p]),1)
        v=np.column_stack([np.zeros(n),y])[np.arange(n),take]
        gains[k]=-v
        print(k,'median rho',report(ranks[k],np.median),'mean regret',report(v-floor),
              'mean gain %.6f'%(-v.mean()),'wins/abstain/loss',sum(v<0),sum(take==0),sum(v>0))
    k='local_float'
    for b in ranks:
        if b==k:continue
        d=gains[k]-gains[b]
        print(k,'minus',b,'delta gain',report(d),'wins/draw/loss',sum(d>0),sum(d==0),sum(d<0),'median delta rho',report(ranks[k]-ranks[b],np.median))
if __name__=='__main__':read(pathlib.Path(sys.argv[1] if len(sys.argv)>1 else 'run2'))
