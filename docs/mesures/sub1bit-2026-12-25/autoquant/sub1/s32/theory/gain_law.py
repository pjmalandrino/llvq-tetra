"""POST HOC. Does one amplification rate, read on T/dose.npz (uniform gain a on the original response), give the mirror ratios and the earlier ones from the response gain alone? ln r = -Lam a. usage: gain_law.py > gain_law.out"""
import numpy as np; from pathlib import Path
D=Path.home()/"llvq-sub1bit-runs/theory10/derive2"; T=np.load(D/"T/dose.npz"); n=[str(x) for x in T["nets"]]; L=lambda t,a:T["kl"][:,n.index(f"t{t:g}_a{a:g}")].mean()
for t in (.03,.1,.3,1.): print(f"T dose {t}: rate d ln L / d a over [-.25, 0] {np.log(L(t,0)/L(t,-.25))/.25:.2f}, over [0, +.25] {np.log(L(t,.25)/L(t,0))/.25:.2f}")
m=np.load("mirror.npz"); tt=m["t"]
for i,c in enumerate(("coder","CUT")):
    for q,t in enumerate(tt):
        A=m["A"][:,i,q].sum(0)[2:]; a=A[:,1].sum()/A[:,0].sum(); ak=np.mean(A[:,1]/A[:,0]); r=m["kl"][:,i,q,1].mean()/m["kl"][:,i,q,0].mean(); lam=np.log(L(.3,0)/L(.3,-.25))/.25 if t>0 else np.log(L(.3,.25)/L(.3,0))/.25
        w=m["kl"][:,i,q,1].mean(-1)/m["kl"][:,i,q,0].mean(-1)
        print(f"{c:5s} t {t:+.2f}: gain pooled {a:+.3f}, mean over groups {ak:+.3f}; ratio measured {r:.3f} (windows {w.round(2).tolist()}), rate implied {-np.log(r)/ak:.2f} (mean gain); predicted with T's rate at dose .3: {np.exp(-lam*ak):.3f} (mean gain) {np.exp(-lam*a):.3f} (pooled)")
