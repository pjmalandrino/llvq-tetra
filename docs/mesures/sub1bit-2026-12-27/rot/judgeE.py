"""usage: judgeE.py model kinds sites. L, Q, split of the gap; paired by window, 2 draws averaged."""
import sys,csv,numpy as np; from pathlib import Path
S=Path(__file__).resolve().parent; w,KI,SI=sys.argv[1],sys.argv[2].split(","),sys.argv[3].split(",")
def G(k,s,t):
    if t=="+R0" and s!="mlp": return np.load(S/f"e/{w}_{k}_plain.npy")
    return np.load(S/f"e/{w}_{k}_{s}_{t}.npy")
f=lambda x,r:f"{100*x.mean()/r:+.2f} ({100*x.std(ddof=1)/8**.5/r:.2f})"; z=lambda x:x.mean()/(x.std(ddof=1)/8**.5)
for k in KI:
    for s in SI:
        try: F0,p,m=(G(k,s,t) for t in ("0","+R0","-R0"))
        except FileNotFoundError: continue
        r=p.mean(); L,Q=(p-m)/2,(p+m)/2-F0; print(f"{w} {k} {s}: F(0) {F0.mean():.5f} F(e) {r:.5f} F(-e) {m.mean():.5f} | in % of F(e): F(e)-F(0) {f(p-F0,r)} | L(e) {f(L,r)} z {z(L):+.1f} | Q(e) {f(Q,r)}")
        for R in ("R1","R2"):
            try: P=[G(k,s,"+"+R+x) for x in "ab"]; M=[G(k,s,"-"+R+x) for x in "ab"]
            except FileNotFoundError: continue
            Pm,Mm=sum(P)/2,sum(M)/2; LR,QR=(Pm-Mm)/2,(Pm+Mm)/2-F0; dr=[f"{100*((a-b)/2).mean()/r:+.2f}/{100*((a+b)/2-F0).mean()/r:+.2f}" for a,b in zip(P,M)]
            print(f"   {R}: F({R}e) {Pm.mean():.5f} F(-{R}e) {Mm.mean():.5f} | L {f(LR,r)} Q {f(QR,r)} (draws L/Q {dr}) | gap F({R}e)-F(e) {f(Pm-p,r)} = odd {f(LR-L,r)} z {z(LR-L):+.1f} + even {f(QR-Q,r)} z {z(QR-Q):+.1f} | even positive on {(QR>Q).sum()}/8 | with -e as the real one: {f(Pm-m,r)}")
