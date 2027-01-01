"""path.py w c : KL along the common amplitude t of every group's error (output frame), t = +-(1/8,1/4,1/2,3/4,1); and along two random sign vectors. Contraction law (C) from t = 1/4."""
from lib7 import *
w,c=sys.argv[1:3]; N=Net(w,c,stride=4); G=[k for k in N.G if k!=(0,"attn")]; ts=(.125,.25,.5,.75,1.); r=np.random.default_rng(7)
res={}
for nm,e in (("all",np.ones(len(G))),("sign0",r.choice([-1,1],len(G)))):
    F={}
    for t in ts:
        for s in(1,-1): F[s*t]=N.KL(dict(zip(G,(s*t*e).tolist())))[0]
    res[nm]=[(t,F[t],F[-t]) for t in ts]
    for t in ts: say(nm,"t",t,"F+/t2 %.4f F-/t2 %.4f ln(F-/F+)/2t %.4f sqrt(F+F-)/t2 %.4f"%(F[t]/t/t,F[-t]/t/t,np.log(F[-t]/F[t])/2/t,(F[t]*F[-t])**.5/t/t))
    for t in(.125,.25):
        T=np.log(F[-t]/F[t])/2/t; Q=F[t]*(T/(1-np.exp(-t*T)))**2; say(nm,f"law (C) read at {t}: T {T:.4f} Q {Q:.4f} -> F(1) {Q*((1-np.exp(-T))/T)**2:.4f} measured {F[1.]:.4f} | F(-1) {Q*((np.exp(T)-1)/T)**2:.4f} measured {F[-1.]:.4f}")
np.savez(H/f"path_{w}_{c}.npz",**{k:np.array(v) for k,v in res.items()})
