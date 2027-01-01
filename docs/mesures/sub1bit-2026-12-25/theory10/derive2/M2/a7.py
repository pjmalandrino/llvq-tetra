import numpy as np
from a1 import R,L,S,sp
z=np.load("lr_16_4.npz"); d=np.load("falls.npz")["D"].mean(2); s=S[:,:,:4].mean(2)
for n in ("ISO","HAND","REP"):
    l=z[n+"_LR_V"].mean(2)
    for nm,p in ((f"L({n})",l),(f"L({n})-S1",l-s),(f".5 L({n})",.5*l)): print("%-14s vs true fall: sum %.3f/%.3f rel rms %.2f rank all %.2f in kind %s"%(nm,p.sum(),d.sum(),np.sqrt(((p-d)**2).sum()/(d**2).sum()),sp(p,d),[round(float(sp(p[:,k],d[:,k])),2) for k in range(3)]))
