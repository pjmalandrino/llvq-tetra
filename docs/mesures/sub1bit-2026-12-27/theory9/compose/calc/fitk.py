"""Development of the predictor of the composition factor from single-group readings only. 31 development arms (all groups, block 0 attention original): 27 of the seven kinds on four models, rtn3, rtn4, gptqh8, rtn2 (reported apart, saturated). usage: fitk.py"""
import numpy as np,itertools; from pathlib import Path
R=Path("/Users/pjmalandrino/llvq-sub1bit-runs"); H=R/"theory9/compose/calc"; KD="neurons product rdelr gausr rdel gaus mirror".split(); D=[]
def feats(s,geo):
    """s: singles by group index; geo rows [k,q,kap,r2,kapM,e2]"""
    k=geo[:,0].astype(int); w=s[k]; q,e2=geo[:,1],geo[:,5]; dl=e2-q; at=k%2==0; f={}
    W=w.sum(); f["S"]=W; f["lnS"]=np.log(W); f["wa"]=w[at].sum()/W
    for n,x in (("dp",np.maximum(dl,0)),("dn",np.maximum(-dl,0)),("e2",e2),("q",q),("lg",np.log(1-2*q+e2)),("r2",geo[:,3]),("adl",np.abs(dl)),("lgp",np.maximum(np.log(1-2*q+e2),0))):
        f[n]=(w*x).sum()/W; f[n+"A"]=(w*x)[at].sum()/W; f[n+"M"]=(w*x)[~at].sum()/W
    f["sdp"]=np.sqrt(np.maximum(dl,0))@w/W; return f
def dev():
    D=[]
    for m in "qpsd":
        j=np.load(R/(f"theory7b/resp/jt_{m}.npz" if m!="d" else "synth/d/jt_d.npz")); s=np.load(R/(f"theory7b/resp/s1_{m}.npz" if m!="d" else "synth/d/s1_d.npz")); g=np.load(R/(f"randvs/law_{m}_1.0.npz" if m!="d" else "synth/d/v1_d.npz"))
        for k in KD:
            if k+"_all" not in j.files: continue
            x=s["at"].copy(); x[1::2]=s["K_"+k][1::2]; x[0]=0; D.append((m,k,feats(x,g[k+"_geo"]),float(j[k+"_all"])))
    for k in ("rtn3","rtn4","gptqh8","rtn2"):
        p=np.load(R/f"synth2/d/pred_T_{k}.npz"); D.append(("q",k,feats(p["s"],p["geo"]),float(np.load(R/f"synth2/d/true_T_{k}.npz")["joint"])))
    return D
def ols(X,y): return np.linalg.lstsq(np.c_[np.ones(len(X)),X],y,rcond=None)[0]
def pr(c,X): return np.c_[np.ones(len(X)),X]@c
if __name__=="__main__":
    D=dev(); U=[d for d in D if d[1]!="rtn2"]; y=np.log([d[3]/d[2]["S"] for d in U]); names=list(U[0][2]); F={n:np.array([d[2][n] for d in U]) for n in names}
    fam=np.array([("one" if d[1] not in("rtn3","rtn4","gptqh8") else "ord") for d in U]); mod=np.array([d[0] for d in U]); kd=np.array([d[1] for d in U])
    for n in names: print(n,"r",round(np.corrcoef(F[n],y)[0,1],2),end=" | ")
    print()
    def loo(ns,g):
        X=np.stack([F[n] for n in ns],1) if ns else np.zeros((len(y),0)); e=np.zeros(len(y))
        for v in set(g): t=g==v; e[t]=y[t]-pr(ols(X[~t],y[~t]),X[t])
        return e
    me=lambda e:100*np.mean(np.abs(np.exp(-e)-1)); res=[]
    pool=[n for n in names if n not in("S",)]
    for r in (0,1,2,3):
        for ns in itertools.combinations(pool,r):
            res.append((me(loo(list(ns),np.arange(len(y)))),me(loo(list(ns),mod)),me(loo(list(ns),kd)),ns))
    for r in (0,1,2,3): 
        for x in sorted([x for x in res if len(x[3])==r],key=lambda x:x[0]+x[1]+x[2])[:6]: print(r,[round(v,1) for v in x[:3]],x[3])
    for d,yy in zip(U,y): print(d[0],d[1],"factor",round(np.exp(yy),2),{n:round(d[2][n],3) for n in ("S","dpA","dpM","dnM","dnA","lg","wa")})
