"""Simulations CPU. Les allocations sont optimisées à coût total constant."""
from experiment import *
from base import agr
from itertools import product
menu=np.array([k for k in product(range(3),repeat=L) if sum(k)==L])
assert len(menu)==1107
def choose(p):
    cost=p[np.arange(L),menu].sum(1)
    return menu[np.argmin(cost)]

def roll(o,x,fixlast=False):
    """Simulateur Lost Response des cellules apprises séparément. Écart de réponse mesuré sur l'original."""
    U,W,B=o.M
    _,S=fw(x,o.M,save=True)
    maps=[];ee=[]
    for i,(h,a) in enumerate(S[:-1]):
        q=o.st[i][1][:o.n]@W[i]
        reg=.01*np.trace(q.T@q)/D
        g=np.linalg.solve(q.T@q+reg*np.eye(D),q.T)
        maps.append([g@opt[8][:o.n] for opt in o.opts[i]])
        ee.append([act(h,u)@z-a@W[i] for u,w,lam,A,c,K,ref,z,e,t in o.opts[i]])
    def f(choice=HAND, use=True, exact=False, slope=False, bump=None):
        h=x;cache=[]
        for i,k in enumerate(choice):
            E,A=ee[i][k],maps[i][k] if use else np.zeros((D,D))
            h0,a0=S[i]
            q0=a0@W[i]
            a,c=design(h,U[i])
            dq=a@W[i]-q0
            e=E+dq@A
            if exact and i==L-1: # coût exact de la branche finale isolée sur l'entrée prédite
                u,w,la,aa,cc,kk,rr,z,_,_=o.opts[i][k]
                e=act(h,u)@z-a@W[i]
            cache.append((c,A,e))
            h=h+a@W[i]+e*(1 if bump is None else 1+bump[i])
        hn,inv=read_grad(h)
        z=hn@B
        p=lp(norm(S[-1][0])@B)
        loss=kl(p,z)
        if not slope:return loss
        assert use and not exact
        g=dn((softmax(z,axis=1)-np.exp(p))@B.T,*read_grad(h))/len(h)
        vv=np.zeros(L)
        for i in reversed(range(L)):
            c,A,e=cache[i]
            vv[i]=(g*e).sum()
            g=g+pull((g+g@A.T)@W[i].T,c)
        return loss,vv
    return f

def run(seed):
    rng=np.random.default_rng(seed)
    _,net,_=make(rng)
    cal,x,ev=[rng.normal(size=(size,D)) for size in (128,128,384)]
    o=Bench(net,cal,x,'round')
    s=o.isolated()
    f=roll(o,x)
    est,v=f(slope=True)
    eps=1.e-5
    b=np.sin(np.arange(L))
    np.testing.assert_allclose((f(bump=b*eps)-f(bump=-b*eps))/(2*eps),v@b,atol=1.e-7)
    w=np.maximum(v,.01*np.median(v[v>0])) if np.median(v)<=0 else np.maximum(v,.01*np.median(v))
    k=s[:,1];r=s/k[:,None]
    p={'S1':s,'S3':r*w[:,None],'geom':r*np.sqrt(k*w)[:,None],
       'avg':r*(k/k.sum()+w/w.sum())[:,None],'sec':(np.sqrt(r)-1)*w[:,None]+(np.sqrt(r)-1)**2*k[:,None]}
    for n,use,exact in [('finite',True,False),('fixed',False,False),('end',True,True)]:
        scores=np.zeros((L,3))
        for i in range(L):
            for m in [0,2]:
                choice=HAND.copy();choice[i]=m
                scores[i,m]=f(choice,use,exact)-f(HAND,use,exact)
        p[n]=scores
    tables={k:choose(q) for k,q in p.items()}
    tables['HAND']=HAND.copy()
    # Les candidats prédictifs sont fixés. S2 et les mesures n'interviennent qu'ensuite.
    ref=o.construct(HAND)
    _,v2=o.eval(ref,x,lp(fw(x,net)),True)
    tables['S2']=choose(r*np.maximum(v2,.01*np.median(v2))[:,None])
    true=lp(fw(ev,net))
    out=[]
    for n,xv in tables.items():
        mods=o.construct(xv);h=ev
        for u,w in mods:h=h+act(h,u)@w
        z=norm(h)@net[2]
        out.append(dict(seed=seed,name=n,alloc=''.join(map(str,xv)),kl=kl(true,z),agreement=agr(true,z),predicted_center=est))
    return out
if __name__=='__main__':
    dest=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else 'out.csv')
    with mp.Pool(6) as pool, dest.open('x') as out:
        for i,rs in enumerate(pool.imap(run,range(84000,84048))):
            if not i:
                a=csv.DictWriter(out,fieldnames=list(rs[0]));a.writeheader()
            a.writerows(rs);out.flush()
            print(rs[0]['seed'],flush=True)
