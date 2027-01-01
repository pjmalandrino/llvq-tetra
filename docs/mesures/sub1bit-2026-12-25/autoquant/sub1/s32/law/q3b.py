"""Placebo for S1's score, winner's curse, leverage of single groups. F, six arms."""
from data import *
y=np.array([real(a,"F").mean() for a in ARMS]); LX=np.array([LEV[a] for a in ARMS]); rng=np.random.default_rng(1)
def score(P):
    v=np.array([gains(P,x).sum() for x in LX]); al=(v@y)/(v@v); return spearmanr(v,y)[0],np.sqrt(np.mean((y-al*v)**2)),al
def shuffle(sig=None,scope="kind"):
    w=sh.copy()
    if sig is None:
        for q in range(3): m=np.flatnonzero(KIND==q); w[m]=w[rng.permutation(m)]
    else: w=w*np.exp(sig*rng.standard_normal(84))
    return r*w[:,None]
print("S1 itself: rho %.2f rms %.4f scale %.2f"%score(PR["S1"]))
for nm,f in [("weights S1 permuted among blocks inside each kind",lambda:shuffle())]+[(f"weights S1 times lognormal noise {q}",lambda q=q:shuffle(q)) for q in(.3,.6,1.)]:
    v=np.array([score(f()) for _ in range(4000)]); print(f"{nm:52} rho=1 in {np.mean(v[:,0]>.999):.3f}, median rho {np.median(v[:,0]):.2f}; rms median {np.median(v[:,1]):.4f}, at or under S1's {np.mean(v[:,1]<=score(PR['S1'])[1]):.3f}; at or under R's {np.mean(v[:,1]<=score(PR['R'])[1]):.3f}")
q=np.array([sh[KIND==q].mean() for q in range(3)])[KIND]; print("one mean weight a kind (no block information): rho %.2f rms %.4f scale %.2f"%score(r*q[:,None])); print("scatter of log(R/S1): sd %.2f, log(L/S1) %.2f, log(REP/S1) %.2f"%tuple(np.std(np.log(fl(SL[n])/sh)) for n in("R","L","REP")))
print("\nLEVERAGE: drop groups from S1's price (their moves priced at zero), F")
for nm,m in (("none",[]),("0 v+o",[1]),("27 MLP",[83]),("26,27 MLP",[80,83]),("0 v+o, 26,27 MLP",[1,80,83]),("blocks 0-2",range(9))):
    P=PR["S1"].copy(); P[list(m)]=0; Q=PR["R"].copy(); Q[list(m)]=0; a,b_=score(P),score(Q); print(f"  {nm:18} S1 rho {a[0]:+.2f} rms {a[1]:.4f} | R rho {b_[0]:+.2f} rms {b_[1]:.4f}")
P=np.zeros((84,4)); P[[1,80,83]]=PR["S1"][[1,80,83]]; print("  only 0 v+o, 26, 27 MLP: rho %.2f rms %.4f scale %.2f"%score(P))
print("\nWINDOWS OF F RESAMPLED: is S1's rms (one scale each) under R's, and under REP's?"); D=np.array([real(a,"F") for a in ARMS]); n=[]
V={p:np.array([gains(PR[p],x).sum() for x in LX]) for p in("S1","R","REP","L")}
for lot,D in (("F",D),("V20",np.array([real(a,"V20") for a in ARMS])),("C4",np.array([real(a,"C4") for a in ARMS[:4]]))):
    n=[]
    for _ in range(4000):
        yy=D[:,rng.integers(0,D.shape[1],D.shape[1])].mean(1); k=len(D); n.append([np.sqrt(np.mean((yy-(v[:k]@yy)/(v[:k]@v[:k])*v[:k])**2)) for v in V.values()])
    n=np.array(n); print(f"  {lot}: S1 under R {np.mean(n[:,0]<n[:,1]):.3f}, S1 under REP {np.mean(n[:,0]<n[:,2]):.3f}, S1 under L {np.mean(n[:,0]<n[:,3]):.3f}")
print("\nWINNER'S CURSE: realised/predicted of a price on arms its own optimum chose, and on the others (F)")
own={"R":["S2","S2vo"],"L":["S3"],"S1":[]}
for p in own:
    q=dict(zip(ARMS,y/V[p])); print(f"  {p}: own {[f'{a} {q[a]:.2f}' for a in own[p]]} others {[f'{a} {q[a]:.2f}' for a in ARMS if a not in own[p]]}")
