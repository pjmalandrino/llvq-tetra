import numpy as np
from scipy.stats import spearmanr
J=np.load("w1_joint.npz"); r=np.array(J["rows"]); nm=list(J["names"])[:len(r)]; s=J["signs"][:len(r)]; R=[i for i,x in enumerate(nm) if x.startswith("rand")]
for c,n in ((1,"A"),(3,"B")): x=r[R,c]; print(n,"random: mean",x.mean().round(3),"sd",x.std(ddof=1).round(3),"sd/mean",(x.std(ddof=1)/x.mean()).round(3),"min max",x.min().round(3),x.max().round(3),"ref",r[0,c].round(3),"mean/ref",(x.mean()/r[0,c]).round(3),"all max/min",(r[:,c].max()/r[:,c].min()).round(2),"map spread",(r[:,c-1].max()/r[:,c-1].min()).round(4))
I=[i for i,x in enumerate(nm) if x.startswith("rand") or x in("max","min")]; print("W4 spearman quad, joint A",spearmanr(r[I,4],r[I,1])[0].round(3))
if "max" in nm and "min" in nm: a,b=nm.index("max"),nm.index("min"); print("W3 max/min A",r[a,1]/r[b,1],"B",r[a,3]/r[b,3])
g=np.load("w1_ref.npz")["sA"]; a_=np.load("w1_minus.npz")["a"]
for l,h in (("A0",s[:,0]),("share of S reversed",((s<0)*g).sum(1)/g.sum()),("MLPs reversed",(s[:,1::2]<0).sum(1)),("attn reversed",(s[:,::2]<0).sum(1)),("first 8 blocks reversed",(s[:,:16]<0).sum(1))): print(l,"spearman with joint A over the random draws",spearmanr(h[R],r[R,1])[0].round(2), np.round(h[R],2).tolist())
print("sd sampling: per-window",)
