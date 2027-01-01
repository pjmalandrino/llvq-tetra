"""Loader: prices of the 308 options, tables of the arms, per-window results. Reads only. CPU."""
import os; os.environ.setdefault("OMP_NUM_THREADS","2")
import numpy as np, json
from pathlib import Path
from scipy.stats import spearmanr, kendalltau
H=Path.home()/"llvq-sub1bit-runs"; S=H/"autoquant/sub1"; A2=H/"agent2-2026-12-31/AutoQuant-S3x-Claude/S3x-Claude"; M2=H/"theory10/derive2/M2"
O=json.loads((S/"design/options.json").read_text()); KINDS=("qk","vo","mlp"); I=np.arange(84); KIND=I%3; BLK=I//3
z=np.load(S/"prices/s1.npz"); KL=z["kl"]; SIZE=z["size"].copy(); NLEV=z["levels"]; h=z["hand"]; ok=SIZE>=0
s=np.where(ok,np.nan_to_num(KL).mean(2),np.nan); sh=s[I,h]; r=s/sh[:,None]
Rw=np.load(S/"prices/R.npz")["R"].reshape(84,16); Lw=np.load(S/"prices/L.npz")["L"].reshape(84,16)
_a,_b=np.load(M2/"lr_16_4.npz"),np.load(M2/"lr2.npz")
cat=lambda n:np.concatenate([_a[n+"_V"],_b[n+"_V"]],2).reshape(84,-1)
REPw,HLRw,IREALw=cat("REP_LR"),cat("HAND_LR"),cat("ISO_REAL")
X=np.load(H/"theory10/derive2/X/inplace.npz"); names=[str(n) for n in X["nets"]]
def x_values():
    """TRUE, SOLO, GRAD of experiment X by group, mean over windows. base[w,net], kl[w,net,group,pos]"""
    b=X["base"].mean(-1); k=X["kl"].mean(-1); return b,k,X["grad"]
fl=lambda w:np.maximum(w,.01*np.median(w))
SL=dict(R=Rw.mean(1),L=Lw.mean(1),REP=REPw.mean(1),HLR=HLRw.mean(1),IREAL=IREALw.mean(1))
PR={"S1":s}|{n:r*fl(w)[:,None] for n,w in SL.items()}
def lev(f):
    T=json.loads(Path(f).read_text()); x=[]
    for t in T:
        for g,v in zip(KINDS,([t["q"],t["k"]],t["c"],t["n"])): x.append(next(j for j,c in enumerate(O["levels"][g]) if c["level"]==v))
    return np.array(x)
TAB=dict(S2=S/"prices/alloc_S2.json",S3=S/"prices/alloc_S3.json",S3ROB=S/"s3x/s3rob/S3_ROBUST.json",X=S/"prices/alloc_X.json",S2vo=S/"s3x/pilot/s2vo_table.json",PAIRvo=S/"s3x/pilot/tables/PAIRvo.json")
EV=dict(HAND="build/eval/HAND_s0.npz",S2="build/eval/S2_s0.npz",S3="build/eval/S3_s0.npz",S3ROB="build/eval/S3ROB_s0.npz",X="build/eval/X_s0.npz",S2vo="s3x/pilot/eval/S2vo.npz",PAIRvo="s3x/pilot/eval/PAIRvo.npz")
ARMS=list(TAB); LEV={a:lev(f) for a,f in TAB.items()}; E={a:dict(np.load(S/f)) for a,f in EV.items()}
used=lambda x:int(SIZE[I,x].sum())+O["fixed_bits"]
def gains(P,x): return P[I,h]-P[I,x]          # by group, > 0 is better than HAND
def real(a,lot,q="kl"):
    k=f"{lot}_{q}"
    if k not in E[a]: return None
    d=E["HAND"][k]-E[a][k]; return d if q!="top1" else -100*d
if __name__=="__main__":
    print(names,X["base"].shape,X["groups"][:4]); print({k:(v.sum().round(4)) for k,v in SL.items()},"S1",sh.sum())
    import csv; c=list(csv.DictReader(open(A2/"prix-308.csv")))
    for n in ("S1","S3","REP"):
        P=PR[{"S3":"L"}.get(n,n)]; print(n,"gap to prix-308.csv",max(abs(P[3*int(t["bloc"])+KINDS.index(t["groupe"]),int(t["indice"])]-float(t[n])) for t in c))
    print({a:(used(x),int((x!=h).sum())) for a,x in LEV.items()}); print(sorted(p.name for p in (S/"s3x/pilot/tables").iterdir()))
    b,k,g=x_values(); T=b[:,0:1]-k[:,0]; print("KL",b.mean(0),"TRUE",T.mean(0).sum(),"SOLO",k[:,4].mean(0).sum(),"GRAD",g.mean(0).sum())
