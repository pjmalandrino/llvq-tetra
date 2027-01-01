"""Diagnostic prospectif proposé pour la PR 73 (CPU synthétique, exploratoire)."""
from theory import Game, np, make, compression, D, L
import csv
from multiprocessing import Pool
def integrate(game, a, order):
    # g(t)=ta. Contributions signées pondérées par (1-t).
    nodes,weights=np.polynomial.legendre.leggauss(order)
    out=np.zeros(3)
    for t,w in zip((nodes+1)/2,weights/2):
        terms=game.split(t*a,a,a)
        out+=w*(1-t)*np.array([terms[k] for k in ['G','D','K']])
    return out

def study(seed):
    rng=np.random.default_rng(seed)
    _,net,_=make(rng)
    x=rng.normal(size=(64,D))
    ones=np.ones(L)
    entries=[]
    for arm in ['mask','round','gain']:
        de=-.5*net[1] if arm=='gain' else compression(net,arm,rng)
        obj=Game(net,x,de)
        k0=obj.kl(obj.forward(0*ones)[0])
        meas=lambda a: obj.kl(obj.forward(a)[0])-k0
        level=meas(ones)
        isolated=sum(meas(a) for a in np.eye(L))
        gap=level-isolated
        full=integrate(obj,ones,12)
        coarse=integrate(obj,ones,6)
        single=np.array([integrate(obj,a,10) for a in np.eye(L)])
        assert np.max(abs(single[:,1]))<1e-14
        assert np.max(abs(single.sum(1)-[meas(a) for a in np.eye(L)]))<1e-8
        delta=full-single.sum(axis=0)
        assert abs(level-sum(full))<1e-8
        assert abs(gap-sum(delta))<1e-8
        entries.append(dict(seed=seed,arm=arm,level=level,isolated=isolated,gap=gap,G=full[0],D=full[1],K=full[2],
                    gapG=delta[0],gapD=delta[1],gapK=delta[2],abs_6_12=np.max(abs(coarse-full)),close=level-sum(full)))
    return entries

if __name__=='__main__':
    with Pool(4) as pool, open('level.csv','w') as dest:
        for i,entries in enumerate(pool.imap(study,range(76100,76112))):
            if i==0:
                wr=csv.DictWriter(dest,fieldnames=list(entries[0]))
                wr.writeheader()
            wr.writerows(entries)
            dest.flush()
            print(i,flush=True)
