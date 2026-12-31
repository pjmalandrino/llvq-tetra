"""Extra readings: per-window stability of the verdict; hybrid price (true fall on blocks 0-3, no-forward price elsewhere)."""
import numpy as np
from a1 import S,sp
z=np.load("ident_0_4.npz"); O,C,R=z["O"],z["C2"],z["R"]; F,A,Kx,Qx,Al,Ql=(O[...,i] for i in range(6))
for w in range(4): print("window",w,"blocks 0-3: fall %.3f R %.3f (a) %.3f c1 %.3f c2 %.3f ; blocks 4-27: (a) %.3f c1 %.3f c2 %.3f"%tuple(x[i][:,:,w].sum() for x,i in ((F,slice(0,4)),(R,slice(0,4)),(A-R,slice(0,4)),(Kx-Qx,slice(0,4)),(Qx-Ql,slice(0,4)),(A-R,slice(4,28)),(Kx-Qx,slice(4,28)),(Qx-Ql,slice(4,28)))))
m=lambda x:x.mean(2); F,R,Ql,c,s=m(F),m(R),m(Ql),C.mean((2,3)),m(S[:,:,:4])
sc=lambda p:"rel rms %.2f rank %.2f in kind %s"%(np.sqrt(((p-F)**2).sum()/(F**2).sum()),sp(p,F),[round(float(sp(p[:,k],F[:,k])),2) for k in range(3)])
for n,p in (("R",R),("R/2",R/2),("R-GN/2",R-Ql),("R-probes/2",R-c),("R-S1",R-s)): h=p.copy(); h[:4]=F[:4]; print("%-11s all: %s | true fall on blocks 0-3: %s"%(n,sc(p),sc(h)))
# worst-case knapsack reading: share of the total true fall kept by the 28 (of 84) dearest groups under each price
best=np.sort(F.ravel())[::-1][:28].sum()
for n,p in (("R",R),("R-GN/2",R-Ql),("R-probes/2",R-c),("R-S1",R-s)): print(n,"top 28 captures %.3f of the best"%(F.ravel()[np.argsort(-p.ravel())[:28]].sum()/best))
