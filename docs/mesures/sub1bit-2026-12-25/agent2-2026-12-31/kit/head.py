"""Diagnostic ajouté après lecture de level.csv. Même tirage, dérivation explicite RMSNorm."""
from theory import Game, np, make, compression, D, L, layer, lp, score, norm
import csv
from multiprocessing import Pool

def head_curve(obj,g,d):
    h=obj.x; x=np.zeros_like(h)
    for i,(u,w,e) in enumerate(zip(obj.U,obj.W,obj.de)):
        value,j,_,_=layer(h,u)
        w0=w+g[i]*e
        x=x+j(x)@w0+d[i]*(value@e+obj.bias[i])
        h=h+value@w0+g[i]*obj.bias[i]
    # d²/dt² norm(h+t*x) at t=0
    s2=(h*h).mean(-1,keepdims=True)+1e-5
    b=(h*x).mean(-1,keepdims=True)/s2
    ss=(x*x).mean(-1,keepdims=True)/s2
    q=np.exp(lp(norm(h)@obj.B))
    z2=(((3*b*b-ss)*h-2*b*x)/np.sqrt(s2))@obj.B
    return score(q-obj.p,z2)

def integrate_head(obj,d,order):
    t,w=np.polynomial.legendre.leggauss(order)
    return sum(head_curve(obj,x*d,d)*(1-x)*v for x,v in zip((t+1)/2,w/2))

def run(seed):
    rng=np.random.default_rng(seed)
    _,net,_=make(rng)
    x=rng.normal(size=(64,D))
    ones=np.ones(L)
    entries=[]
    for arm in ['mask','round','gain']:
        de=-.5*net[1] if arm=='gain' else compression(net,arm,rng)
        obj=Game(net,x,de)
        value=obj.kl(obj.forward(ones)[0])
        full=integrate_head(obj,ones,12)
        single=sum(integrate_head(obj,a,10) for a in np.eye(L))
        entries.append((seed,arm,value,full,single))
    return entries

if __name__=='__main__':
    data={(int(r['seed']),r['arm']):r for r in csv.DictReader(open('level.csv'))}
    with Pool(4) as pool, open('heads.csv','w') as f:
        wr=csv.writer(f)
        wr.writerow(['seed','arm','K_head','K_head_iso','gap_head','gap_internal'])
        for entries in pool.imap(run,range(76100,76112)):
            for seed,arm,check,full,iso in entries:
                r=data[seed,arm]
                assert abs(float(r['level'])-check)<1e-10
                wr.writerow([seed,arm,full,iso,full-iso,float(r['gapK'])-(full-iso)])
            f.flush()
