"""POST HOC, from frozen/s1.npz (real) and s2.npz (map). O: panel x node x window x position x (GN, NL, <q-p,Z_T>, ...). direct = NL - Z_T, fixed = Z_T."""
import numpy as np, json
from pathlib import Path
T=Path(__file__).resolve().parents[2]; a=np.load(T/"frozen/s1.npz"); b=np.load(T/"frozen/s2.npz"); ids=[str(i) for i in a["ids"]]
P={p["id"]:p for p in json.loads((T/"interact/panels.json").read_text())["panels"]}
ex=lambda O:dict(GN=O[...,0],DIR=O[...,1]-O[...,2],FIX=O[...,2])
R,M=ex(a["O"]),ex(b["O"]); n7=np.array([not i.startswith("q07") for i in ids]); al=np.ones(12,bool)
rms=lambda x:float(np.sqrt((x**2).mean())); rng=np.random.default_rng(3); IX=rng.integers(0,16,(4000,16))
def sc(m,r): return float((m*r).sum()/(m*m).sum())
print("KL real",a["KL"].mean((1,2)).round(3),"\nKL map ",b["KL"].mean((1,2)).round(3),"\nmean ratio map/real",round(float(b["KL"].mean()/a["KL"].mean()),3))
print("\n1. PANEL MEANS: rms map / rms real, r (uncentred), best scale of the map")
for k in R:
    for nm,s in (("12 panels",al),("without q07",n7)):
        r,m=(x[k].mean((1,2,3))[s] for x in (R,M)); rw,mw=(x[k].mean((1,3))[s] for x in (R,M))
        bs=[(rms(mw[:,i].mean(1))/rms(rw[:,i].mean(1)),sc(mw[:,i].mean(1),rw[:,i].mean(1))) for i in IX]; q=np.percentile(bs,[2.5,97.5],0)
        print(f"  {k:4s}{nm:12s} rms ratio {rms(m)/rms(r):.2f} [{q[0,0]:.2f},{q[1,0]:.2f}]  cos {float((m*r).sum()/np.sqrt((m*m).sum()*(r*r).sum())):+.2f}  scale {sc(m,r):.2f} [{q[0,1]:.2f},{q[1,1]:.2f}]")
print("\n2. POSITION LEVEL (each scored position, node by node), DIRECT: rms ratio map/real, cosine, best scale")
print("panel  downstream groups of the pairs (ab,ac,db,dc)                rms ratio  med|.| ratio  cos   scale | panel mean map/real | |mean|/rms real, map (1e-3)")
nm=lambda k:("A" if k%2==0 else "M")+str(k//2); rows=[]
for i,p in enumerate(ids):
    q=P[p]["q"]; dn=[nm(max(q[x],q[y])) for x,y in ("ab","ac","db","dc")]; dist=[abs(q[x]-q[y]) for x,y in ("ab","ac","db","dc")]
    r,m=R["DIR"][i].ravel(),M["DIR"][i].ravel(); rr=(rms(m)/rms(r),float(np.median(abs(m))/np.median(abs(r))),float((m*r).sum()/np.sqrt((m*m).sum()*(r*r).sum())),sc(m,r),m.mean()/r.mean()); rows.append(rr)
    print(f"  {p} {','.join(dn):22s} gaps {str(dist):18s} {rr[0]:.2f} {rr[1]:.2f} {rr[2]:+.2f} {rr[3]:.2f} | {rr[4]:+.2f} | {abs(r.mean())/rms(r):.4f} {abs(m.mean())/rms(m):.4f}  rms {1e3*rms(r):.1f} {1e3*rms(m):.1f}")
x=np.array(rows); print("  median over panels",np.median(x,0).round(2))
print("\n3. WINDOW LEVEL (mean over nodes and positions): DIRECT rms ratio, cos, scale by panel")
for i,p in enumerate(ids):
    r,m=R["DIR"][i].mean((0,2)),M["DIR"][i].mean((0,2)); print(f"  {p} {rms(m)/rms(r):.2f} {float((m*r).sum()/np.sqrt((m*m).sum()*(r*r).sum())):+.2f} {sc(m,r):.2f}")
print("\n4. HEAVY TAILS: share of sum r^2 in the top 1 % of positions, real / map direct"); 
for i,p in enumerate(ids): f=lambda y:np.sort((y.ravel()**2))[::-1]; t=lambda y:f(y)[:len(f(y))//100].sum()/f(y).sum(); print(f"  {p} {t(R['DIR'][i]):.2f} {t(M['DIR'][i]):.2f}",end="")
print("\n\n5. same table for GN at position level: rms ratio, cos, scale")
for i,p in enumerate(ids):
    r,m=R["GN"][i].ravel(),M["GN"][i].ravel(); print(f"  {p} {rms(m)/rms(r):.2f} {float((m*r).sum()/np.sqrt((m*m).sum()*(r*r).sum())):+.2f} {sc(m,r):.2f}")
