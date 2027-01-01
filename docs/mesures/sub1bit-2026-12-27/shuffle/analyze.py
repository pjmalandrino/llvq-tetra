"""usage: analyze.py models(csv) coders(csv)  -> groups_<model>.csv and printed tables. Definitions: PREDICT-M.md section (a)."""
import sys,csv,numpy as np; from pathlib import Path
S=Path(__file__).resolve().parent; KS=("d","-d","other","-other","iso"); NB=10000
def load(w,c):
    z=np.load(S/f"d/{w}_{c}.npz"); a={}
    for (k,nm,s,ver),r,u in zip(z["keys"],z["rows"],z["sums"]): a.setdefault((int(k),nm.rstrip("12"),float(s),ver),[]).append((r,u))
    o={}
    for key,v in a.items():
        u=np.mean([x[1] for x in v],0).sum(1); t=v[0][0][0]; c_=u[1]/u[0]; r2=u[2]/u[0]; o[key]=dict(t=t,tmean=v[0][0][1],c=c_,r2=r2,I2=1+r2-2*c_,p=-np.log(max(c_,1e-3))/np.log1p(t),draws=len(v),n=int(z["ntok"]))
    return o
def share(pd,po,pi):          # medians of p over groups, then the ratio of gaps in ln p. A median p(other) <= 0 (memory at least perfect) = everything taken back: share +inf. No positive gap: share nan
    a,b,c=np.median(pd,-1),np.median(po,-1),np.median(pi,-1)
    with np.errstate(all="ignore"): L=np.where((a>0)&(c>0),np.log(a/c),np.nan); sh=np.where(b>0,np.log(a/b)/L,np.inf); return np.where(L>0,sh,np.nan),L
def boot(o,ks,s,ver,seed=0,bal=False):
    P=np.array([[o[(k,nm,s,ver)]["p"] for k in ks] for nm in ("d","other","iso")])
    if bal: P[1]=[-np.log(max((o[(k,"other",s,ver)]["c"]+o[(k,"-other",s,ver)]["c"])/2,1e-3))/np.log1p(o[(k,"d",s,ver)]["t"]) for k in ks]   # balanced: c averaged over the shuffled vector and its opposite
    i=np.random.default_rng(seed).integers(0,len(ks),(NB,len(ks))); sh,L=share(*P); shb,Lb=share(*P[:,i]); q=lambda x:np.percentile(x[~np.isnan(x)],[2.5,97.5],method="nearest") if (~np.isnan(x)).any() else (np.nan,np.nan); return float(sh),q(shb),float(L),q(Lb),float(np.mean(Lb>0))
if __name__=="__main__":
    for w in sys.argv[1].split(","):
        rows=[]; M2={}
        for c in sys.argv[2].split(","):
            if not (S/f"d/{w}_{c}.npz").exists(): print("missing",w,c); continue
            o=load(w,c); G=sorted({k[0] for k in o})
            for (k,nm,s,ver),x in o.items():
                if ver=="residual": y=o[(k,nm,s,"raw")]; rows.append([w,c,s,k//2,"MLP" if k%2 else "attention",nm]+[f"{x[f]:.6g}" for f in ("t","c","r2","I2","p")]+[x["n"],x["draws"],f"{x['tmean']:.6g}"]+[f"{y[f]:.6g}" for f in ("c","r2","I2","p")])
            for ver in ("residual","raw"):
                for z,n in ((1,"MLP"),(0,"attention")):
                    ks=[k for k in G if k%2==z]
                    for s in (.25,1.):
                        m=lambda f,nm:float(np.median([f(o[(k,nm,s,ver)]) for k in ks])); sh,ci,L,Lc,fr=boot(o,ks,s,ver); sb_,cb,*_=boot(o,ks,s,ver,bal=True); od=lambda a,b_:float(np.median([(o[(k,b_,s,ver)]["c"]-o[(k,a,s,ver)]["c"])/2/(1-(o[(k,b_,s,ver)]["c"]+o[(k,a,s,ver)]["c"])/2) for k in ks])); i2=[m(lambda x:x["I2"]/x["t"],nm) for nm in KS]
                        print(f"{w} {c:4s} {ver:8s} {n:9s} s {s:4} n {len(ks)} t {m(lambda x:x['t'],'d'):.4f} | p "+" ".join(f"{nm} {m(lambda x:x['p'],nm):.2f}" for nm in KS)+f" | share {sh:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] gap {L:.2f} [{Lc[0]:.2f}, {Lc[1]:.2f}] gap>0 {fr:.2f} | balanced share {sb_:.2f} [{cb[0]:.2f}, {cb[1]:.2f}] | odd/even part of 1-c: d {od('d','-d'):+.2f} other {od('other','-other'):+.2f} | c d {m(lambda x:x['c'],'d'):.3f} iso {m(lambda x:x['c'],'iso'):.3f} r2 d {m(lambda x:x['r2'],'d'):.3f} iso {m(lambda x:x['r2'],'iso'):.3f} | I2/t "+" ".join(f"{v:.2f}" for v in i2))
                        if s==.25 and ver=="residual": M2[(n,c)]=i2
        if M2:
            for n in ("MLP","attention"):
                cs=[c for (a,c) in M2 if a==n and c[0]!="t"]
                for j,nm in enumerate(KS):
                    v=[M2[(n,c)][j] for c in cs]
                    if v: print(f"M2 {w} {n} {nm}: I2/t at .25 by coder",dict(zip(cs,np.round(v,2).tolist())),"max/min",round(max(v)/min(v),2))
        with open(S/f"groups_{w}.csv","w",newline="") as f: x=csv.writer(f); x.writerow("model coder scale block group displacement t c r2 I2 p tokens draws t_mean c_raw r2_raw I2_raw p_raw".split()); x.writerows(rows)
