"""Question 1: predicted gain of each price against the realised gain, by arm, then by window."""
from data import *
from itertools import permutations
b,k,g=x_values(); TRUE=(b[:,0:1]-k[:,0]).mean(0); SOLOX=k[:,4].mean(0)
P=dict(S1=PR["S1"],R=PR["R"],L=PR["L"],REP=PR["REP"])
def exactp(a,c):
    n=len(a); o=spearmanr(a,c)[0]; ra=np.argsort(np.argsort(a)); 
    return o,np.mean([abs(np.corrcoef(ra,p)[0,1])>=abs(o)-1e-9 for p in permutations(range(n))])
G={p:np.array([gains(P[p],LEV[a]).sum() for a in ARMS]) for p in P}
print("PREDICTED gain against HAND, nat (computed)"); print("arm     "+"".join(f"{p:>9}" for p in P)+"  | realised: F KL   C4 KL  V20 KL | F top1  C4 top1 V20 top1 (points)")
RE={(l,q):np.array([real(a,l,q).mean() if real(a,l,q) is not None else np.nan for a in ARMS]) for l in("F","C4","V20") for q in("kl","top1")}
for i,a in enumerate(ARMS): print(f"{a:8}"+"".join(f"{G[p][i]:9.4f}" for p in P)+"  |        "+" ".join(f"{RE[l,'kl'][i]:7.4f}" for l in("F","C4","V20"))+" | "+" ".join(f"{RE[l,'top1'][i]:7.2f}" for l in("F","C4","V20")))
print("\nRATIO realised/predicted"); 
for l in ("F","C4","V20"):
    for p in P:
        q=RE[l,"kl"]/G[p]; imp=[i for i,a in enumerate(ARMS) if a!="X" and np.isfinite(q[i])]; print(f"{l:4}{p:4}"," ".join(f"{a}:{x:.2f}" for a,x in zip(ARMS,q)),f"| max/min without X {q[imp].max()/q[imp].min():.2f}")
print("\nSpearman (exact two-sided p over permutations), Kendall pairs right; six arms, four on C4")
for l in ("F","C4","V20"):
  for q in ("kl","top1"):
    y=RE[l,q]; m=np.isfinite(y)
    for p in P:
        o,pv=exactp(G[p][m],y[m]); n=m.sum(); right=sum((G[p][m][i]-G[p][m][j])*(y[m][i]-y[m][j])>0 for i in range(n) for j in range(i)); w=[a for a in np.array(ARMS)[m] if a!="X"]; mm=m&(np.array(ARMS)!="X"); o2,p2=exactp(G[p][mm],y[mm])
        x=G[p][m]; al=(x@y[m])/(x@x); print(f"{l:4}{q:5}{p:4} rho {o:+.2f} p {pv:.3f} pairs {right}/{n*(n-1)//2} | without X rho {o2:+.2f} p {p2:.3f} | one scale {al:.3f} rms left {np.sqrt(np.mean((y[m]-al*x)**2)):.4f}")
print("\nPAIRS of arms on F KL: sign of each price and separation of the realised difference (5,000 draws)")
rng=np.random.default_rng(0); ix=rng.integers(0,44,(5000,44))
for i in range(6):
    for j in range(i):
        d=real(ARMS[i],"F")-real(ARMS[j],"F"); lo,hi=np.percentile(d[ix].mean(1),[2.5,97.5]); print(f"{ARMS[i]:7}-{ARMS[j]:7} realised {d.mean():+.4f} [{lo:+.4f},{hi:+.4f}] "+("sep " if lo*hi>0 else "    ")+" ".join(f"{p} {G[p][i]-G[p][j]:+.4f}{'' if (G[p][i]-G[p][j])*d.mean()>0 else '!'}" for p in P))
print("\nPER WINDOW: gain against HAND's own KL on the window")
for l in ("F","C4"):
    H0=E["HAND"][l+"_kl"]
    for a in ARMS:
        d=real(a,l)
        if d is None: continue
        pr=H0*d.sum()/H0.sum(); r2=1-((d-pr)**2).sum()/((d-d.mean())**2).sum(); print(f"{l:3}{a:7} mean {d.mean():+.4f} sd {d.std(ddof=1):.4f} cv {d.std(ddof=1)/abs(d.mean()):.2f} share of windows with the mean's sign {np.mean(d*d.mean()>0):.2f} rho with HAND KL {spearmanr(H0,d)[0]:+.2f}  R2 of a constant share of HAND's KL {r2:+.2f}  slope {np.polyfit(H0,d,1)[0]:+.3f}")
    A=[a for a in ARMS if real(a,l) is not None]; C=np.corrcoef([real(a,l) for a in A]); print("   correlation of gains across windows",A,"\n",C.round(2))
