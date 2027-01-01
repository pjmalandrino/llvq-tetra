"""Comparisons that analyze.py does not make. No model."""
from analyze import A; import numpy as np,hashlib; from pathlib import Path
g=np.random.default_rng(1); U=[r for r in A.values() if r["scored"] and not r["seen"]]; L=("Sp","K0","added","v1","F","v3","v4","train"); E=np.array([[r["err"][n] for n in L] for r in U])*100; mo=np.array([r["model"] for r in U]); print(len(U),"arms")
def boot(R,B=4000):
    """v4 against the train assembly: validation windows and train windows both resampled, one draw shared by all arms"""
    o=[]
    for _ in range(B):
        i,j=g.integers(0,32,32),g.integers(0,32,32); J=[r["t"]["joint"][i].mean() for r in R]; o.append(np.mean([abs(r["pw"]["v4"][i].mean()/k-1) for r,k in zip(R,J)])-np.mean([abs(r["pw"]["train"][j].mean()/k-1) for r,k in zip(R,J)]))
    return 100*np.percentile(o,[2.5,97.5])
for s in ("all",)+tuple(sorted(set(mo))):
    m=np.ones(len(U),bool) if s=="all" else mo==s; e=np.abs(E[m]); d=e[:,6]-e[:,7]; print(s,"v4 - train assembly",round(d.mean(),2),"windows",boot([r for r,k in zip(U,m) if k]).round(2)," v4 wins",int((d<0).sum()),"of",len(d))
    for n in range(7):
        if n==6: continue
        d=e[:,6]-e[:,n]; b=[d[g.integers(0,len(d),len(d))].mean() for _ in range(4000)]; print("   v4 -",L[n],round(d.mean(),2),"over arms [",*np.percentile(b,[2.5,97.5]).round(2),"] v4 nearer on",int((d<0).sum()),"of",len(d))
print("by damage band (joint, nat): mean |error|"); jt=np.array([r["joint"] for r in U])
for a,z in ((0,.05),(.05,.2),(.2,1),(1,9)):
    m=(jt>=a)&(jt<z); print(f"  {a} to {z}: {m.sum()} arms",{n:round(float(np.abs(E[m,i]).mean()),1) for i,n in enumerate(L)})
print("by coder:"); K=np.array(["rounding" if r["kind"][0]=="r" else "GPTQ ind" if r["kind"][2]=="i" else "GPTQ seq" if r["kind"][0]=="g" else "under 1 bit" for r in U])
for k in sorted(set(K)):
    for s in sorted(set(mo)):
        m=(K==k)&(mo==s)
        if m.any(): print("  ",s,k,m.sum(),"signed mean",{n:round(float(E[m,i].mean()),1) for i,n in enumerate(L)})
P=dict(reversed(l.split()) for l in open("PREDICT.sha256")); bad=[f for f,h in P.items() if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h]; print("hashes that fail:",bad,"of",len(P))
c=[l.split(" ",6) for l in open("clock.txt")]; T={}; 
for l in open("clock.txt"):
    t,w=l[:28],l[29:].strip(); T[w.replace(" frozen","").replace(".md","").split(" (")[0]]=t[11:19]
print("order PREDICT < TRAIN < joint:",all(T["PREDICT-"+k[6:-5]]<=T["TRAIN-"+k[6:-5]]<=v for k,v in T.items() if k.startswith("joint")),sum(k.startswith("joint") for k in T))
