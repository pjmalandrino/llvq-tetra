"""Referee: noise floor and paired comparisons, from files on disk only. numpy, CPU."""
import numpy as np, itertools
from pathlib import Path
R=Path("/Users/pjmalandrino/llvq-sub1bit-runs"); S=R/"synth2/d"; C=R/"theory9/compose/calc"
print("== 1 window spread of the joint")
W={}
for n in ("T_neurons","T_gptqh8","G_rtn2"): W[n]=np.load(S/f"pa_{n}.npz")["K"]
for n in "rtn3 rtn3k rtn4 rtn4k gptqa8 gptqa8k gptqw8".split(): W["key_"+n]=np.load(C/f"key_{n}.npz")["joint"]
for n in ("rtn3","rtn4"): W["pleias_"+n]=np.load(C/f"prtn_{n}.npz")["joint"]
for n,x in W.items(): cv=x.std(ddof=1)/x.mean(); print(f"{n:16s} n {len(x)} mean {x.mean():.4f} cv {100*cv:5.1f} % se(mean) {100*cv/len(x)**.5:4.1f} % | se for 8 windows {100*cv/8**.5:4.1f} %")
cv=[x.std(ddof=1)/x.mean() for n,x in W.items() if n!="G_rtn2"]; print("median cv trained",round(100*np.median(cv),1),"-> se 8 windows",round(100*np.median(cv)/8**.5,1))
print("corr by window T neurons vs hybrid",np.corrcoef(W["T_neurons"],W["T_gptqh8"])[0,1].round(2))
lr=np.log(W["key_gptqa8"]/W["key_gptqw8"]); print("GPTQ ratio by window",np.exp(lr).round(2),"geo mean",np.exp(lr.mean()).round(2),"se ln",(lr.std(ddof=1)/2).round(3),"t3 95% CI",np.exp(lr.mean()+np.array([-1,1])*3.182*lr.std(ddof=1)/2).round(2))
for a,b_ in (("rtn4","gptqw8"),("rtn3","rtn3k"),("rtn4","rtn4k"),("gptqa8","gptqa8k"),("rtn3","gptqa8")):
    l=np.log(W["key_"+a]/W["key_"+b_]); print(" ratio",a,"/",b_,np.exp(l).round(2),"CI",np.exp(l.mean()+np.array([-1,1])*3.182*l.std(ddof=1)/2).round(2))
print("== 2 draws of v3 (two each)")
D={}
for f in sorted(S.glob("pred_*.npz")): z=np.load(f); D[f.stem[5:]]=z["v3"]
D.update({"lawE_"+f.stem[5:]:np.load(f) for f in S.glob("lawE_*.npy")}); D.update({"F_"+f.stem[5:]:np.load(f) for f in S.glob("lawF_*.npy")})
Dan={"neurons":[1.8863,1.9063],"product":[2.8164,2.7258],"rdel":[2.5713,2.5736],"gaus":[3.1316,3.1313],"rdelr":[2.4245,2.4083],"gausr":[2.33,2.3592],"mirror":[5.4637,5.5797]}
D.update({"Danube_"+k:np.array(v) for k,v in Dan.items()})
r=[]
for k,v in D.items():
    d=abs(np.log(v[0]/v[1])); r.append((k,d)); print(f"{k:20s} {np.round(v,4)} gap {100*d:.2f} %")
t=np.array([d for k,d in r if not k.startswith(("G","F_G","R"))]); print("sd of one draw, trained",round(100*np.sqrt((t**2/2).mean()),2),"% ; of a mean of two",round(100*np.sqrt((t**2/4).mean()),2),"%")
print("v3 pred vs lawE.log rerun of v3 (other generator state): rtn3 6.327 vs 6.284, rtn4 .813 vs .834, hybrid 2.111 vs 2.107")
print("== 3 window SET to window SET: 32 train windows against 8 validation windows")
A={"q":{"neurons":(1.248,1.1693),"product":(2.0393,1.9299),"rdel":(1.6568,1.5894),"gaus":(1.9611,1.8436),"rdelr":(1.5429,1.4428),"gausr":(1.4579,1.2963),"mirror":(3.0169,3.1188),"rtn2":(10.8003,11.0153),"rtn3":(5.9743,5.7627),"rtn4":(.8601,.9342),"gptqh8":(2.5899,2.3787)}}
for m in "pd":
    a=np.load(R/f"synth/d/trainrival_{m}.npz"); b=np.load(R/("theory7b/resp/jt_p.npz" if m=="p" else "synth/d/jt_d.npz")); A[m]={k:(float(a[k]),float(b[k+"_all"])) for k in a.files}
for m,x in A.items(): l=np.array([np.log(u/v) for u,v in x.values()]); print(m,"mean ln ratio",l.mean().round(3),"sd",l.std(ddof=1).round(3),"rms",np.sqrt((l**2).mean()).round(3),"mean abs %",round(100*np.mean(abs(np.exp(l)-1)),1))
