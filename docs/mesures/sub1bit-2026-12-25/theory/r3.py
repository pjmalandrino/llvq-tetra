# separability, elasticities per block; other models
import numpy as np,csv,re
from pathlib import Path
from a1 import M,R,rd
bs=[0.5,0.75,1.0,1.5]
def g(b,k):
    d,f=M[b]; return f.get(k) or d[k]
for grp,c in (("mlp","neurons"),("mlp","product"),("attn","product")):
    K=np.array([[float(M[b][0][L,grp,c,"coded"]["kl"]) for b in bs] for L in range(3,28)]); E=np.array([[float(M[b][0][L,grp,c,"coded"]["E"]) for b in bs] for L in range(3,28)])
    r=np.log([[float(M[b][0][L,grp,c,"coded"]["bpw"]) for b in bs] for L in range(3,28)]); lk=np.log(K); le=np.log(E)
    sl=np.array([np.polyfit(r[i],lk[i],1)[0] for i in range(25)]); se=np.array([np.polyfit(le[i],lk[i],1)[0] for i in range(25)]); ser=np.array([np.polyfit(r[i],le[i],1)[0] for i in range(25)])
    res=lk-lk.mean(1,keepdims=True)-lk.mean(0)+lk.mean()
    dev=(sl-sl.mean())[:,None]*(r-r.mean(1,keepdims=True))
    g0=lk.mean(0); loc=np.diff(g0)/np.diff(r.mean(0))
    print(grp,c,f"exp {sl.mean():.3f} sd {sl.std(ddof=1):.3f} | rms residual {res.std():.4f}, of it from slopes {dev.std():.4f} | KL~E^ {se.mean():.2f} (sd {se.std():.2f}) E~rate {ser.mean():.2f} | local exponents of g {np.round(loc,2)}")
    # mix explanation at 1.0
    kf=np.array([float(M[1.0][0][L,grp,c,"float"]["kl"]) for L in range(3,28)]); kc=K[:,2]
    ef=np.array([float(M[1.0][0][L,grp,c,"float"]["E"]) for L in range(3,28)]); ec=E[:,2]
    print("   cut share of KL at 1.0: mean",(kf/kc).mean().round(3),"range",(kf/kc).min().round(2),(kf/kc).max().round(2)," KL/E cut over KL/E code: ",np.round((kf/ef)/((kc-kf)/(ec-ef)),2))
    print("   corr exponent vs share",np.corrcoef(-sl,kf/kc)[0,1].round(2), "noise-only spread of slopes expected from se:", np.round(np.mean([float(M[1.0][0][L,grp,c,'coded']['kl_se'])/K[i,2] for i,L in enumerate(range(3,28))]),3))
# S of three models at 1.0
def S(full,first,nb,cut):
    d={(int(r["block"]),r["group"],r["candidate"],r["kind"]):r for r in rd(full)}; f={(int(r["block"]),r["group"],r["candidate"],r["kind"]):r for r in rd(first)}
    o={}
    for k in ("coded","float"):
        v=np.array([[float((f.get((L,g,c,k)) or d[L,g,c,k])["kl"]) for L in range(nb)] for g,c in (("mlp","neurons"),("attn","product"))]); o[k]=v
    return o
C=R/"carto"
for n,a,b,nb in (("q06",C/"Qwen3-0.6B-Base@da87bfb6/map.csv",R/"crible/q06-bpw1.0-first-restored/map.csv",28),("q17",C/"Qwen3-1.7B-Base@ea980cb0/map.csv",C/"first3-q17-first-restored/map.csv",28),("smol",R/"cuda_port/maps/smol/full/map.csv",R/"cuda_port/maps/smol/first/map.csv",32)):
    o=S(a,b,nb,0); v=o["coded"]; w=o["float"]
    print(n,"S",v.sum().round(4),"mlp",v[0].sum().round(3),"attn",v[1].sum().round(3),"attn0",v[1,0].round(3),"without block0",v[:,1:].sum().round(3),"float share",(w.sum()/v.sum()).round(3),"per block",(v.sum()/nb).round(4)); print("   ",np.round(v.sum(0),3))
