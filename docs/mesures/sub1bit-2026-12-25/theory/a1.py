# maps, S by part, KL/E, runs
import csv,re,math,numpy as np
from pathlib import Path
R=Path.home()/"llvq-sub1bit-runs"
def rd(p): return list(csv.DictReader(open(p)))
base={0.5:"crible/q06-bpw0.5",0.75:"crible/q06-bpw0.75",1.0:"carto/Qwen3-0.6B-Base@da87bfb6",1.5:"crible/q06-bpw1.5",2.0:"crible/q06-bpw2.0"}
def load(b):
    d={}
    for r in rd(R/base[b]/"map.csv"): d[int(r["block"]),r["group"],r["candidate"],r["kind"]]=r
    f={}
    for r in rd(R/f"crible/q06-bpw{b}-first-restored/map.csv"): f[int(r["block"]),r["group"],r["candidate"],r["kind"]]=r
    return d,f
M={b:load(b) for b in base}
if __name__=="__main__":
    fp=11.81764
    for b in base:
        d,f=M[b]; g=lambda k:float((f.get(k) or d[k])["kl"])
        mlp=np.array([g((L,"mlp","neurons","coded")) for L in range(28)]); at=np.array([g((L,"attn","product","coded")) for L in range(28)])
        S=mlp.sum()+at.sum()
        t=(R/f"CR_b{b}_s0.log").read_text(); g5=(R/f"CR_b{b}_s0_g512.log").read_text()
        p0,p1,k0,k1=map(float,re.search(r"perplexity ([\d.]+) -> ([\d.]+) on 20.*held-out KL ([\d.]+) -> ([\d.]+)",g5).groups())
        e0,e1=math.log(p0/fp),math.log(p1/fp)
        st=[float(x) for x in re.findall(r"\|student - teacher\|\^2 / \|teacher\|\^2 ([\d.]+)",t)]
        fit=re.search(r"\] E_fit (.*)",t).group(1)
        bits=float(d[5,"mlp","neurons","coded"]["bpw"])
        print(b,f"S {S:.4f} mlp {mlp.sum():.4f} attn {at.sum():.4f} first3 {mlp[:3].sum()+at[:3].sum():.3f} | e0 {e0:.3f} KLho {k0:.3f} e0/S {e0/S:.3f} KL0/S {k0/S:.3f} e0/KL {e0/k0:.3f} | e1 {e1:.3f} KL1 {k1:.3f} ratio e {e1/e0:.3f} KL {k1/k0:.3f} e1/KL1 {e1/k1:.3f}", [round(x,3) for x in st])
        print("  mlp",np.round(mlp,4)); print("  attn",np.round(at,4)); print(fit)
