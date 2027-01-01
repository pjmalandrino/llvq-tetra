"""POST HOC, after check_price.out. One common scale allowed (fitted on the arms, so a diagnostic and not a price); leave-one-arm-out; window bootstrap of F. usage: price_posthoc.py > price_posthoc.out"""
import numpy as np,csv; from check_price import *
from pathlib import Path
e={a:np.load(A/f)for a,(t,f) in ARM.items()}; H=np.load(A/"build/eval/HAND_s0.npz"); print("keys of an eval file:",{k:H[k].shape for k in H.files if "F" in k or "kl" in k.lower()})
rows=list(csv.DictReader(open(Path.home()/"llvq-sub1bit-runs/agent2-2026-12-31/AutoQuant-S3x-Claude/S3x-Claude/prix-308.csv"))); K_={k:i for i,k in enumerate(K)}
rep=np.zeros(84)
for q in rows:
    i=3*int(q["bloc"])+K_[q["groupe"]]
    if int(q["indice"])==h[i]: rep[i]=float(q["REP"])
print("REP sum at hand %.3f"%rep.sum()); X={a:lev(A/t) for a,(t,_) in ARM.items()}; y=np.array([real[a] for a in ARM])
WW=dict(R=W["R (assembled HAND)"],L=W["L (S3)"],REP=rep)
def show(n,p):
    k=(p@y)/(p@p); loo=[]
    for i in range(6): j=np.arange(6)!=i; kk=(p[j]@y[j])/(p[j]@p[j]); loo.append(y[i]-kk*p[i])
    print(f"{n:12s} as is rms {np.sqrt(((y-p)**2).mean()):.4f} | best scale {k:.2f} rms {np.sqrt(((y-k*p)**2).mean()):.4f} leave-one-arm-out {np.sqrt(np.mean(np.square(loo))):.4f} | order best to worst "+" ".join(np.array(list(ARM))[np.argsort(p)]))
print("realised order"," ".join(np.array(list(ARM))[np.argsort(y)]))
show("S1",np.array([-V("S1",WW["R"],X[a]).sum() for a in ARM]))
for wn,w in WW.items():
    for f in ("S2","PAR","NEST"): show(f"{f} {wn}",np.array([-V(f,w,X[a]).sum() for a in ARM]))
print("additive law D(x) against S1 sum: HAND .9439 / %.3f = %.3f;"%(s0.sum(),.9439/s0.sum())," ".join(f"{a} {(.9439+real[a])/S[r,X[a]].sum():.3f}" for a in ARM))
