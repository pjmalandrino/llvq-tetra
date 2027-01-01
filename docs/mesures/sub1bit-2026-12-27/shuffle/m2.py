"""usage: m2.py model coders. Kappa line: spread between coders (max over min) of the median over groups of I2/t at scale .25, residual; paired bootstrap over groups."""
import sys; from analyze import *
w=sys.argv[1]; cs=sys.argv[2].split(","); O={c:load(w,c) for c in cs}
for z,n in ((1,"MLP"),(0,"attention")):
    ks=sorted({k[0] for k in O[cs[0]] if k[0]%2==z}); i=np.random.default_rng(0).integers(0,len(ks),(NB,len(ks)))
    for nm in KS:
        A=np.array([[O[c][(k,nm,.25,"residual")]["I2"]/O[c][(k,nm,.25,"residual")]["t"] for k in ks] for c in cs]); m=np.median(A,1); B=np.median(A[:,i],-1); r=B.max(0)/B.min(0); r2=np.median((A.max(0)/A.min(0)))
        print(f"{w} {n:9s} {nm:6s} n {len(ks)}",dict(zip(cs,m.round(2).tolist())),f"max/min {m.max()/m.min():.2f} [{np.percentile(r,2.5):.2f}, {np.percentile(r,97.5):.2f}] | per group, median {r2:.2f}")
