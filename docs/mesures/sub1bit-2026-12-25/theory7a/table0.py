"""Every zero-step point on disk against its map. computed from maps and logs. kappa = Z0/(S-A0)."""
import csv,re,math,os,sys
R=os.path.expanduser("~/llvq-sub1bit-runs/")
def rd(p): return {(int(r["block"]),r["group"],r["candidate"],r["kind"]):float(r["kl"]) for r in csv.DictReader(open(R+p))}
def S(full,first,c):
    a=rd(full); f=rd(first) if first and os.path.exists(R+first) else {}; n=max(k[0] for k in a)+1
    g=lambda L,t,cc:f.get((L,t,cc,"coded"),a.get((L,t,cc,"coded"),float("nan")))
    return sum(g(L,"mlp",c) for L in range(n)),sum(g(L,"attn","product") for L in range(n)),g(0,"attn","product"),n
def Z(log):
    t=open(R+log).read(); m=re.findall(r"perplexity ([\d.]+) on \d+ windows \(FP ([\d.]+)\)",t)[-1]; return math.log(float(m[0])/float(m[1]))
q="carto/Qwen3-0.6B-Base@da87bfb6/map.csv"; qf="carto/first3-q06-first-restored/map.csv"; p="carto/pleias-350m/Pleias-350m-Preview@f175e52d%s/map.csv"
T=[("Q06 1.0 neurons",q,qf,"neurons","Z0_Q06_b1.0.log"),("Q06 1.0 products",q,qf,"product","Z0GP_Q06_b1.0.log")]
for b in("0.5","0.75","1.5"): T.append((f"Q06 {b} neurons",f"crible/q06-bpw{b}/map.csv",f"crible/q06-bpw{b}-first-restored/map.csv","neurons",f"Z0_Q06_b{b}.log"))
T+=[("PLE 1.0 neurons",p%"",p%"-first-restored","neurons","Z0G_Pleias-350m-Preview_b1.0.log"),("PLE 1.0 products",p%"",p%"-first-restored","product","Z0GP_PLE_b1.0.log"),
("Q17 1.0 neurons","carto/Qwen3-1.7B-Base@ea980cb0/map.csv","carto/first3-q17-first-restored/map.csv","neurons","Z0G_Q17_b1.0.log"),
("SM 1.0 neurons (cuda map)","cuda_port/maps/smol/full/map.csv","cuda_port/maps/smol/first/map.csv","neurons","Z0_SM_b1.0.log")]
print("point,MLP,ATT-A0,A0,S-A0,Z0,kappa")
if __name__=="__main__":
  for n,a,f,c,l in T:
    m,t,a0,_=S(a,f,c); z=Z(l); print(f"{n},{m:.4f},{t-a0:.4f},{a0:.4f},{m+t-a0:.4f},{z:.4f},{z/(m+t-a0):.3f}")
