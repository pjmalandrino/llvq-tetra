"""Reader of the duel, lines of PREDICTIONS.md. usage: read_duel.py half|hand"""
import numpy as np,sys; from pathlib import Path
z=np.load(Path(__file__).resolve().parent/f"duel_{sys.argv[1]}.npz"); n=len(z["solo_noise"]); rng=np.random.default_rng(0); B=rng.integers(0,n,(4000,n)); m=lambda k:z[k].mean(-1); ss={"coder":z["solo_coder"].sum(1),"noise":z["solo_noise"].sum(1)}
def ci(f,*a): x=[f(*[q[b].mean() for q in a]) for b in B]; return f"{f(*[q.mean() for q in a]):.3f} [{np.quantile(x,.025):.3f}, {np.quantile(x,.975):.3f}]"
print(sys.argv[1],"windows",n,"noise level median",np.median(z["sig"][1:]).round(3)); rat=lambda a,b:a/b; dif=lambda a,b:a-b
for c in ("coder","noise"): print(f"{c}: sum of solos {ss[c].mean():.3f}, joint {m(c+' live').mean():.3f}, fixed {m(c+' fixed').mean():.3f}, no response {m(c+' none').mean():.3f} | joint / solos {ci(rat,m(c+' live'),ss[c])} | fixed / joint {ci(rat,m(c+' fixed'),m(c+' live'))}")
print("D1 solos, noise - coder (wanted below 0):",ci(dif,ss["noise"],ss["coder"])); print("D2 joint, noise - coder (wanted above 0):",ci(dif,m("noise live"),m("coder live")))
print("D3 (joint/solos) noise over coder (wanted above 1.5):",ci(lambda a,b,c,d:(a/b)/(c/d),m("noise live"),ss["noise"],m("coder live"),ss["coder"]))
for c in ("coder","noise"):
    g=lambda s,r:m(f"{c} half s{s:+d} r{r:+d}"); print(f"D4 {c}: R",ci(lambda a,b,p,q:(np.log(a/b)+np.log(p/q))/4,g(1,1),g(1,-1),g(-1,1),g(-1,-1)),"| O",ci(lambda a,b:np.log(a/b)/2,g(1,0),g(-1,0)),"| six losses",{f"{s:+d}{r:+d}":round(float(g(s,r).mean()),3) for s in (1,-1) for r in (1,0,-1)})
