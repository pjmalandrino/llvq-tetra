"""P6: predicted change of KL of the six arms built, under S2's price, PAR and NEST. Realised values on F: read already, for analysis only. usage: check_price.py > check_price.out"""
import json,csv,numpy as np
from pathlib import Path
A=Path.home()/"llvq-sub1bit-runs/autoquant/sub1"; O=json.loads((A/"design/options.json").read_text())["levels"]; K=("qk","vo","mlp")
z=np.load(A/"prices/s1.npz"); S=z["kl"].mean(-1); h=z["hand"]; r=np.arange(84); s0=S[r,h]
def lev(p):
    t=json.loads(Path(p).read_text()); x=[]
    for row in t: x+=[[o["level"] for o in O["qk"]].index([row["q"],row["k"]]),[o["level"] for o in O["vo"]].index(row["c"]),[o["level"] for o in O["mlp"]].index(row["n"])]
    return np.array(x)
ARM=dict(S2=("prices/alloc_S2.json","build/eval/S2_s0.npz"),S3=("prices/alloc_S3.json","build/eval/S3_s0.npz"),S3ROB=("s3x/s3rob/S3_ROBUST.json","build/eval/S3ROB_s0.npz"),X=("prices/alloc_X.json","build/eval/X_s0.npz"),S2vo=("s3x/pilot/tables/S2vo.json","s3x/pilot/eval/S2vo.npz"),PAIRvo=("s3x/pilot/tables/PAIRvo.json","s3x/pilot/eval/PAIRvo.npz"))
real=dict(S2=-.09010,S3=-.06642,S3ROB=-.09670,X=.08466,S2vo=-.02589,PAIRvo=-.02125)   # journal points 424 to 426 and agent 2's table
W={"R (assembled HAND)":np.load(A/"prices/R.npz")["R"].mean(2).ravel(),"L (S3)":np.load(A/"prices/L.npz")["L"].mean(2).ravel()}
def V(name,w,x):
    q=S[r,x]/s0; c=np.sqrt(q)
    return dict(S2=w*(1-q),PAR=w*(1-c)-s0*(1-c)**2,NEST=(w-s0)*(1-q),S1=s0-S[r,x],LIN=w*(1-c))[name]
if __name__=="__main__":
    print("hand-level sums: S1 %.3f"%s0.sum(),*[f"{k} {w.sum():.3f}" for k,w in W.items()])
    print("curve s(m)/s(hand), median over groups, by kind and level:",{k:[round(float(np.median((S[j::3]/s0[j::3,None])[:,m])),2) for m in range(4)] for j,k in enumerate(K)})
    for wn,w in W.items():
        print("slope:",wn)
        for f in ("S1","S2","LIN","PAR","NEST"):
            o=[];pr=[]
            for a,(t,_) in ARM.items(): p=-V(f,w,lev(A/t)).sum(); pr.append(p); o.append(real[a]/p)
            o=np.array(o); q=np.array([real[a] for a in ARM]); pr=np.array(pr); print(f"  {f:5s}"," ".join(f"{a} {p:+.3f} ({x:.2f})" for a,p,x in zip(ARM,pr,o)),f"| max/min {o.max()/o.min():.2f} in [.5,1.5] {((o>.5)&(o<1.5)).sum()}/6 | rms {np.sqrt(((q-pr)**2).mean()):.4f}")
