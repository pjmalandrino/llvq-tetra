"""Noise and leverage: exact numbers used in RESULT.md. Bootstrap over groups inside kinds (falls), over windows (level)."""
import numpy as np
from a1 import R,L,S,KH,KP,sp
g=np.random.default_rng(0); d_=L-R; e=d_.mean(2); print("signed excess %.3f: block 0 %.3f, blocks 1-3 %.3f, blocks 4-26 %.3f, block 27 %.3f"%(e.sum(),e[0].sum(),e[1:4].sum(),e[4:27].sum(),e[27].sum()))
print("squared error share of block 0: %.2f"%((e[0]**2).sum()/(e**2).sum()))
w=g.integers(0,16,(2000,16)); print("level KP/KH 16 windows %.3f [%.3f, %.3f]"%(KP.mean()/KH.mean(),*np.percentile(KP[w].mean(1)/KH[w].mean(1),[2.5,97.5])))
z=np.load("lr2.npz"); y=np.load("lr_16_4.npz"); c=lambda n,wh:np.concatenate([y[f"{n}_{wh}_K"],z[f"{n}_{wh}_K"]])
KI,KL=c("ISO","REAL"),c("HAND","LR"); w=g.integers(0,8,(4000,8)); f=lambda a,b:"%.3f [%.3f, %.3f]"%(a.mean()/b.mean(),*np.percentile(a[w].mean(1)/b[w].mean(1),[2.5,97.5]))
print("8 windows: KP/KH",f(KP[:8],KH[:8]),"= own error KP/K(ISO)",f(KP[:8],KI),"x object K(ISO)/KH",f(KI,KH[:8]),"; LR(HAND)/KH",f(KL,KH[:8]))
V=lambda n,wh:np.concatenate([y[f"{n}_{wh}_V"],z[f"{n}_{wh}_V"]],-1); lh,ri,r,l=V("HAND","LR").mean(2),V("ISO","REAL").mean(2),R[:,:,:8].mean(2),L[:,:,:8].mean(2)
for nm,a,b in (("saved L vs R(HAND)",l,r),("saved L vs R(ISO)",l,ri),("L(HAND) vs R(HAND)",lh,r),("R(ISO) vs R(HAND)",ri,r)):
    B=[[sp(a[i,k],b[i,k]) for k in range(3)] for i in g.integers(0,28,(1000,28))]; print("8 windows",nm,"in kind",[f"{sp(a[:,k],b[:,k]):.2f} [{np.percentile(np.array(B)[:,k],2.5):.2f}, {np.percentile(np.array(B)[:,k],97.5):.2f}]" for k in range(3)])
B=[[sp(lh[i,k],r[i,k])-sp(l[i,k],r[i,k]) for k in range(3)] for i in g.integers(0,28,(2000,28))]; print("gain in kind of the right codes",np.percentile(B,[2.5,50,97.5],axis=0).round(2).T.tolist())
d=np.load("falls.npz")["D"].mean(2); a4=lambda X:X[:,:,:4].mean(2)
for nm,p in (("R",a4(R)),("R-S1",a4(R)-a4(S)),("saved L",a4(L))):
    B=[[sp(p[i,k],d[i,k]) for k in range(3)] for i in g.integers(0,28,(1000,28))]; print("vs fall",nm,[f"{sp(p[:,k],d[:,k]):.2f} [{np.percentile(np.array(B)[:,k],2.5):.2f}, {np.percentile(np.array(B)[:,k],97.5):.2f}]" for k in range(3)])
p=[[sp((a4(R)-a4(S))[i,k],d[i,k])-sp(a4(R)[i,k],d[i,k]) for k in range(3)] for i in g.integers(0,28,(2000,28))]; print("rank gain of -S1 over R",np.percentile(p,[2.5,50,97.5],axis=0).round(2).T.tolist())
