"""Referee: v3 against its competitors, all cells on disk; selection by arm; dumb rivals."""
import numpy as np, itertools
from pathlib import Path
R=Path("/Users/pjmalandrino/llvq-sub1bit-runs"); S=R/"synth2/d"
cells=[] # (set, model, kind, joint, dict of predictions)
for k in "rtn2 rtn3 rtn4 gptqh8 neurons product mirror gaus".split():
    z=np.load(S/f"pred_T_{k}.npz"); J=float(np.load(S/f"true_T_{k}.npz")["joint"]); F=float(np.load(S/f"lawF_T_{k}.npy").mean())
    cells.append(("ord" if k[:3]in("rtn","gpt") else "dev1b","T",k,J,dict(S=float(z["S"]),K0=float(z["K0"]),v1=float(z["v1"]),v3=float(z["v3"].mean()),F=F)))
for k in "rtn2 rtn3 rtn4 neurons".split():
    z=np.load(S/f"pred_G_{k}.npz"); J=float(np.load(S/f"true_G_{k}.npz")["joint"]); cells.append(("twin","G",k,J,dict(S=float(z["S"]),K0=float(z["K0"]),v1=float(z["v1"]),v3=float(z["v3"].mean()),F=float(np.load(S/f"lawF_G_{k}.npy").mean()))))
a=np.load(R/"synth/d/v23_d.npz"); b=np.load(R/"synth/d/v1_d.npz"); j=np.load(R/"synth/d/jt_d.npz")
for k in "neurons product rdelr gausr rdel gaus mirror".split(): s,K0,v2,v3=a[k]; cells.append(("danube","D",k,float(j[k+"_all"]),dict(S=s,K0=K0,v2=v2,v3=v3,v1=float(b[k][1]))))
# development ratios (synth/NOTES.md section 3)
dq=dict(neurons=(1.04,1.03,.91),product=(1.03,.94,.91),rdel=(1.03,1.01,.97),gaus=(.94,1.,1.),rdelr=(1.04,1.05,.93),gausr=(1.10,1.16,.98),mirror=(.56,.78,.93)); dp=dict(neurons=(1.14,1.20,1.06),product=(1.11,1.11,1.),rdel=(.96,1.03,1.03),gaus=(.91,.95,1.05),rdelr=(1.06,1.11,1.01),gausr=(1.06,1.23,1.02),mirror=(.65,.72,.91))
seen={"p":{"neurons","gausr","mirror","gaus"},"q":{"neurons"}}; dev=[]
for m,x in (("q",dq),("p",dp)):
    for k,(v1,v2,v3) in x.items(): dev.append(("seen" if k in seen[m] else "nine",m,k,1.,dict(v1=v1,v2=v2,v3=v3)))
E=lambda c,l:100*(c[4][l]/c[3]-1)
def summ(name,cs,laws):
    print(f"{name:34s} n {len(cs):2d} | "+" | ".join(f"{l}: mean {np.mean([abs(E(c,l)) for c in cs]):.1f} max {max(abs(E(c,l)) for c in cs):.1f}" for l in laws)+f" | v3 nearer than v1 on {sum(abs(E(c,'v3'))<abs(E(c,'v1')) for c in cs)}")
G=lambda s:[c for c in cells if c[0]==s]
summ("development, seen",[c for c in dev if c[0]=="seen"],("v1","v2","v3")); summ("nine frozen cells",[c for c in dev if c[0]=="nine"],("v1","v2","v3"))
summ("Danube blind, seven",G("danube"),("S","K0","v1","v2","v3")); summ("Danube blind, four",G("danube")[:4],("S","K0","v1","v2","v3")); summ("ordinary, four",G("ord"),("S","K0","v1","F","v3")); summ("ordinary without 2 bits",G("ord")[1:],("S","K0","v1","F","v3")); summ("T one-bit (known joints)",G("dev1b"),("S","K0","v1","F","v3")); summ("twin G",G("twin"),("S","K0","v1","F","v3"))
fz=[c for c in dev if c[0]=="nine"]+G("danube")+G("ord")+G("twin"); summ("ALL cells frozen before reading",fz,("v1","v3")); fz2=[c for c in fz if c[2]!="mirror"]; summ("  same without the mirror",fz2,("v1","v3")); summ("  trained only, without mirror",[c for c in fz2 if c[1]!="G"],("v1","v3"))
al=dev+G("danube")+G("ord")+G("twin"); summ("ALL cells, 14+7+4+4",al,("v1","v3")); x=np.array([E(c,"v3") for c in al]); print("v3 signed: mean",x.mean().round(1),"sd",x.std(ddof=1).round(1),"by model",{m:round(float(np.mean([E(c,'v3') for c in al if c[1]==m])),1) for m in "qpDTG"})
print("== subsets of the four ordinary arms: how often v3 is best on the mean"); O=G("ord")
for r in (1,2,3,4):
    for sub in itertools.combinations(O,r):
        e={l:np.mean([abs(E(c,l)) for c in sub]) for l in ("S","K0","v1","F","v3")}; print(r,[c[2] for c in sub],{l:round(v,1) for l,v in e.items()},"best",min(e,key=e.get))
print("== signed scale: v3 biased low? ordinary",[round(E(c,'v3'),1) for c in O])
print("== dumb rivals on T, leave one arm out: joint = J(1-exp(-A S^p)) not used; ln joint = a + b ln S")
T=[c for c in cells if c[1]=="T"]
for cs,n in ((O,"ordinary only"),(T,"all eight")):
    er=[]
    for i in range(len(cs)):
        u=[c for l,c in enumerate(cs) if l!=i]; X=np.log([c[4]["S"] for c in u]); Y=np.log([c[3] for c in u]); p=np.polyfit(X,Y,1); er.append(100*(np.exp(np.polyval(p,np.log(cs[i][4]["S"])))/cs[i][3]-1))
    print(n,"LOO power law in S': errors",np.round(er,1),"mean abs",np.mean(np.abs(er)).round(1))
print("geometric mean of K0 and v3 etc, ordinary:",{l:np.round([E(c,l) for c in O],1).tolist() for l in ("K0","v1","F","v3")})
print("== added redraw against replaced (memcheck), law over measured"); m=np.array([.91,.93,1.06,.92,1.11,.99,.98]); ad=np.array([1.22,1.26,1.36,1.08,1.34,1.14,1.16]); print("v3 mean abs",100*abs(m-1).mean().round(3),"add",100*abs(ad-1).mean().round(3),"nearer on",(abs(m-1)<abs(ad-1)).sum(),"of 7")
print("== Danube rival with the mean ratio of three models instead of the 0.6B's"); 
rt={}
for w in "qps":
    J=np.load(R/f"theory7b/resp/jt_{w}.npz"); s=np.load(R/f"theory7b/resp/s1_{w}.npz")
    for k in "neurons product rdelr gausr rdel gaus mirror".split():
        if "K_"+k in s.files and k+"_all" in J.files: rt.setdefault(k,[]).append(float(J[k+"_all"])/float(np.nansum(np.where(np.arange(len(s["K_"+k]))==0,0,s["K_"+k]))))
print({k:np.round(v,2).tolist() for k,v in rt.items()})
