"""Exploratory audit on endpoints. Pricing windows 4-7, goal is restoration on 0-3. No new trajectory."""
from robust import *
from recount import fetch,price
from scipy.stats import spearmanr
def go(root):
    sub=root/'autoquant/sub1';o,a,t,z,R,L=fetch(sub);b=a['size']
    m2=root/'theory10/derive2/M2'
    with np.load(m2/'ident_0_4.npz',allow_pickle=False) as f:d=f['O'][:,:,:,0].reshape(84,4)
    with np.load(m2/'lr2.npz',allow_pickle=False) as f:rep=f['REP_LR_V'].reshape(84,4)
    print('M2, 4 price windows 0-3, observed gain by returning one MLP to the original, no downstream refit')
    for g in [0,2,3,4,26,27]:
        print(g,round(d[3*g+2].mean(),6),d[3*g+2].round(5))
    s=a['kl'][:,:,4:8].mean(-1)
    p={'S1':s,'S3':predict(s,L[:,4:8].mean(1))['S3'],'REP':predict(s,rep.mean(1))['S3']}
    h=t['HAND']; cap=o['cap_bits']-o['fixed_bits']
    x,_,opts,info=robust(p,b,cap,h)
    r=price(s,R[:,4:8].mean(1))
    u=optimize(r,b,cap,h)
    k=d.mean(1)
    print('endpoint ranks, individually re-solved allocations. descriptive proxy gain in units of endpoint rescaled by S1 levels')
    for n,y in {**opts,'ROBUST':x,'S2':u}.items():
        q=price(s,k) # same floor as selector for this endpoint weighting diagnostic
        print(n, -q[np.arange(84),y].sum().round(6),y[2::3])
    print("ranks of price at centre with real endpoint. overall, qk, vo, mlp.")
    w={'S1':s[:,1],'S3':L[:,4:8].mean(1),'REP':rep.mean(1),'S2':R[:,4:8].mean(1)}
    for n,u in w.items():
        print(n,np.round([spearmanr(u[sl],k[sl]).statistic for sl in (slice(None),slice(0,None,3),slice(1,None,3),slice(2,None,3))],4))
if __name__=='__main__':go(Path(sys.argv[1]))
