"""singles.py w c [c2 ..] : MLP singles and joint (A0 original) of several variants on the same positions; attention products as the map. S' uses attention singles of the first."""
from lib7 import *
w,cs=sys.argv[1],sys.argv[2:]; att=None
for c in cs:
    N=Net(w,c,stride=4); G=[k for k in N.G if k!=(0,"attn")]
    if att is None: att=np.array([N.KL({k:1})[:2] for k in N.G if k[1]=="attn"]); say("attention S'",att[1:].sum(0),"A0",att[0])
    m=np.array([N.KL({k:1})[:2] for k in N.G if k[1]=="mlp"]); j=N.KL({k:1 for k in G}); a=N.KL({k:1 for k in N.G}); jm=N.KL({k:1 for k in G if k[1]=="mlp"})
    S=m[:,0].sum()+att[1:,0].sum(); say(f"{w} {c:14s} MLP S {m[:,0].sum():.4f} S' {S:.4f} | joint(A0 orig) KL {j[0]:.4f} CE {j[1]:.4f} ratio {j[0]/S:.3f} | all KL {a[0]:.4f} CE {a[1]:.4f} | mlp joint {jm[0]:.4f} ratio {jm[0]/m[:,0].sum():.3f}")
    np.savez(H/f"singles_{w}_{c}.npz",mlp=m,att=att,joint=j,all=a); del N
