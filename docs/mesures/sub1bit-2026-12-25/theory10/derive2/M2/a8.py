"""Held-out windows 4-7 (the choice was made on 0-3). Saved truth: R.npz (HAND)."""
import numpy as np
from a1 import R,L,S,KH,KP,sp
z=np.load("lr2.npz"); y=np.load("lr_16_4.npz"); g=lambda n,w,f:(y[f"{n}_{w}_{f}"] if n!="HANDREP" else z[f"{n}_{w}_{f}"][...,:4]) ; h=lambda n,w,f:(z[f"{n}_{w}_{f}"] if n!="HANDREP" else z[f"{n}_{w}_{f}"][...,4:])
def line(nm,k,v,kt,vt):
    p,t=v.mean(2),vt.mean(2); f=lambda a:(np.sqrt(((p-t)[a:]**2).sum()/(t[a:]**2).sum()),[round(float(sp(p[a:,q],t[a:,q])),2) for q in range(3)])
    b=[np.median([sp(v[:,q][:,w].mean(1),vt[:,q][:,w].mean(1)) for w in np.random.default_rng(3).integers(0,4,(50,4))]) for q in range(3)]
    print("  %-26s KL %.3f true %.3f ratio %.3f | L,R rel rms %.2f rank all %.2f in kind %s | blocks 3-27 rel rms %.2f in kind %s"%(nm,k.mean(),kt.mean(),k.mean()/kt.mean(),f(0)[0],sp(p,t),f(0)[1],*f(3)))
for nm,a,G in (("windows 0-3 (choice)",slice(0,4),g),("windows 4-7 (held out)",slice(4,8),h)):
    print(nm,"KL HAND per window",KH[a].round(3)); line("saved L",KP[a],L[:,:,a],KH[a],R[:,:,a]); line("one scale on L (fit on 0-3)",KP[a]*KH[:4].sum()/KP[:4].sum(),L[:,:,a]*(L[:,:,:4].mean(2)*R[:,:,:4].mean(2)).sum()/(L[:,:,:4].mean(2)**2).sum(),KH[a],R[:,:,a])
    for n in ("HAND","HANDREP","REP"): line("L("+n+")",G(n,"LR","K"),G(n,"LR","V"),KH[a],R[:,:,a])
    ko,vo=G("ISO","REAL","K"),G("ISO","REAL","V"); line("saved L on its OWN object",KP[a],L[:,:,a],ko,vo); line("R(ISO), the object swap",ko,vo,KH[a],R[:,:,a])
