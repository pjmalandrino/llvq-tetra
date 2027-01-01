import csv,glob,numpy as np
from pathlib import Path
R=Path.home()/"llvq-sub1bit-runs"
def rd(p): return {(int(r["block"]),r["group"],r["candidate"],r["kind"]):float(r["kl"]) for r in csv.DictReader(open(p))} if Path(p).exists() else {}
def g(a,f,n):
    k=lambda L,gr,c:f.get((L,gr,c,"coded"),a.get((L,gr,c,"coded")))
    return np.array([k(L,"mlp","neurons") for L in range(n)]),np.array([k(L,"attn","product") for L in range(n)])
C=R/"crible";T=R/"theory/smol_logs"
def smol1():
    return [next(iter(glob.glob(str(R/f"cuda_port/maps/smol/{d}/**/map.csv"),recursive=True)),"") for d in ("full","first")]
M={}
for b in ("0.5","0.75","1.5"): M["q",b]=g(rd(C/f"q06-bpw{b}/map.csv"),rd(C/f"q06-bpw{b}-first-restored/map.csv"),28)
M["q","1.0"]=g(rd(R/"carto/Qwen3-0.6B-Base@da87bfb6/map.csv"),rd(C/"q06-bpw1.0-first-restored/map.csv"),28)
for b in ("0.5","0.75","1.5"): t=b.replace(".","p"); M["s",b]=g(rd(T/f"map_{t}.csv"),rd(T/f"map_{t}-first-restored.csv"),32)
a,f=smol1(); M["s","1.0"]=g(rd(a),rd(f),32)
M["17","1.0"]=g(rd(R/"carto/Qwen3-1.7B-Base@ea980cb0/map.csv"),rd(R/"carto/first3-q17-first-restored/map.csv"),28)
if __name__=="__main__":
    for k,(m,a) in M.items():
        print(k,"S",(m.sum()+a.sum()).round(3),"mlp",m.sum().round(3),"attn",a.sum().round(3),"| mlp q'ters",[x.sum().round(3) for x in np.array_split(m,4)],"attn",[x.sum().round(3) for x in np.array_split(a,4)])
