# growth of the run's own KL along depth (tail KL at the dose step, blocks 0..b compressed and trained, rest original) against the map's running sum
import re,csv,numpy as np
from pathlib import Path
R=Path.home()/"llvq-sub1bit-runs"
rd=lambda p:{(int(r["block"]),r["group"],r["candidate"],r["kind"]):float(r["kl"]) for r in csv.DictReader(open(p))}
def vec(full,first,n):
    a,f=rd(full),rd(first); g=lambda k:f.get(k,a[k]); return np.array([g((L,"mlp","neurons","coded"))+g((L,"attn","product","coded")) for L in range(n)])
q=vec(R/"carto/Qwen3-0.6B-Base@da87bfb6/map.csv",R/"crible/q06-bpw1.0-first-restored/map.csv",28); s=vec(R/"cuda_port/maps/smol/full/map.csv",R/"cuda_port/maps/smol/first/map.csv",32)
for n,v,p in (("q",q,R/"CR_b1.0_s0.log"),("smol",s,R/"theory/smol_logs/1p0.log")):
    k={int(L):min(float(x) for x in re.findall(r"beta [\d.]+ ([\d.]+)",l)) for L,l in re.findall(r"block (\d+) dose [\d.]+: (.*)",p.read_text())}
    b=sorted(k); K=np.array([k[i] for i in b]); C=np.cumsum(v)[b]; print(n,"block: run KL / map sum = ratio"); print("  ".join(f"{i}:{x:.3f}/{c:.3f}={x/c:.2f}" for i,x,c in zip(b,K,C)))
    d=np.diff(K); print("  increment by thirds / map", [(round(float(K[j]-K[i]),3),round(float(C[j]-C[i]),3),round(float((K[j]-K[i])/(C[j]-C[i])),2)) for i,j in ((0,3),(3,len(b)//3),(len(b)//3,2*len(b)//3),(2*len(b)//3,len(b)-4),(len(b)-4,len(b)-1))])
