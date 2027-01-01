"""natural knobs: share deleted, noise level; amplitude 1. usage: o2.py q|p|s"""
from olib import *
w=sys.argv[1]; b=Arms(w); b.tag="o2"; b.res={}; say("start"); org=[{t:b.org.layers[l].get_submodule(ch.PATHS[t]).weight.data for t in TS} for l in range(b.n)]
def mk(kind,l,x):
    o=org[l]; g=torch.Generator().manual_seed(1000+l)
    if kind=="del": d=o["down"].clone(); d[:,torch.randperm(d.shape[1],generator=g).to(DEV)[:int(round(x*d.shape[1]))]]=0; return {**o,"down":d}
    return {t:v+x*v.norm()/(v.numel()**.5)*torch.randn(v.shape,generator=g).to(DEV) for t,v in o.items()}
def one(l,x):
    k=2*l+1
    for t in TS: b.m.layers[l].get_submodule(ch.PATHS[t]).weight.data=x[t]
    b.e[k]=b.raw(b.m,k,b.H[k])-b.raw(b.org,k,b.H[k]); return b.single(k,1.)
for kind,x0,top in (("del",.3,.98),("noise",.3,3.)):
    A=[];X=[]
    for l in range(b.n):
        lo,hi,x=0.,top,x0
        for _ in range(10):
            K=one(l,mk(kind,l,x)); r=K/b.tg[2*l+1]
            if abs(r-1)<.015: break
            lo,hi=(x,hi) if r<1 else (lo,x); y=x*r**(-1 if kind=="del" else -.5); x=y if lo<y<hi else (lo+hi)/2
        A.append(mk(kind,l,x)); X.append(x)
    b.run(kind+"_natural",A,match=False,extra="knob med %.2f"%np.median(X))
    for mode in ("group","row"): C,be=b.scale(A,mode); b.run(f"{kind}_natural_{mode}",C,np.ones(b.N),extra="beta %.2f"%np.median(be))
