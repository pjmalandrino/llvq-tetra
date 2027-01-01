"""Price diagnostics only. R approximates the S2 ranking and is not a measurement of new builds."""
from robust import *
from recount import fetch,price,load,array
from itertools import combinations
def run(root):
    sub=root/'autoquant/sub1'
    cfg,a,t,z,R,L=fetch(sub);s=a['kl']
    _,b,P=scenarios(root);cap=cfg['cap_bits']-cfg['fixed_bits'];h=t['HAND']
    m2=root/'theory10/derive2/M2'
    rep=np.column_stack([np.load(m2/f,allow_pickle=False)['REP_LR_V'].reshape(84,4) for f in ('lr_16_4.npz','lr2.npz')])
    def readset(ix):
        av=s[:,:,ix].mean(-1)
        p=predict(av,L[:,ix].mean(1));d={k:p[k] for k in ('S1','S3')}
        d['REP']=predict(av,rep[:,ix].mean(1))['S3']
        return d
    def audit(p,held,verbose=False):
        x,G,opts,info=robust(p,b,cap,h)
        # no reference price or evaluation when choosing x.
        assert np.array_equal(opts['S1'],optimize(p['S1'],b,cap,h))
        s2=price(s[:,:,held].mean(-1),R[:,held].mean(-1))
        s2opt=optimize(s2,b,cap,h)
        gain=lambda u:-s2[np.arange(84),u].sum()
        print('scores, percent of S2 proxy optimum on',len(held),'windows','and objective',round(100*info['min'],2))
        if verbose:
            assert np.array_equal(array(Path(__file__).parent/'candidates/S3_ROBUST.json',cfg),x)
            print('proxy gain (NOT KL), number changes vs S2, 27th block')
        for n,u in {**opts,'ROBUST':x,'S2':s2opt}.items():
            print(n,round(gain(u)*100/gain(s2opt),2),round(gain(u),6),sum(u!=s2opt),u[-3:])
        if verbose:
            for n in ('HAND','S2','S3','X','PAIRvo','S2vo','S1'):
                print('existing allocation under scenarios',n,{k:round(v,5) for k,v in fractions(G,t[n]).items()})
            for keep in combinations(p,2):
                k={n:p[n] for n in keep}
                y,__,___,d=robust(k,b,cap,h)
                print('pair',keep,'changed vs robust',sum(x!=y),'normalized payoffs',np.round(list(fractions(G,y).values()),4),'S2 proxy',round(gain(y),6))
        return x
    print('full published prices, 8 windows for REP'); base=audit(P,np.arange(16),True)
    half=audit(readset(np.arange(8)),np.arange(8,16))
    print('changes from 8 to 16',sum(base!=half))
    for ix in [np.arange(4),np.arange(4,8)]:
        print('training windows',ix); audit(readset(ix),np.arange(8,16))
    rng=np.random.default_rng(12643)
    obs=[]
    for _ in range(50):
        ix=rng.integers(8,size=8)
        q=readset(ix)
        u,G,opts,d=robust(q,b,cap,h)
        obs.append([sum(half!=u),u[2],u[-1],min(fractions(G,half).values()),d['min']])
    print('resampling 8, 50 draws, changes vs 8, MLP 0/27 indices, payoff fixed 8, reoptimized')
    print(np.round(np.quantile(obs,[.025,.5,.975],axis=0),4))
    print('MLP 27 counts',np.bincount(np.array(obs)[:,2].astype(int),minlength=4))
if __name__=='__main__':run(Path(sys.argv[1]))
