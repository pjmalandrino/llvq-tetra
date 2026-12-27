import numpy as np
from pathlib import Path
from math import comb
R=Path("/Users/pjmalandrino/llvq-sub1bit-runs"); S=R/"synth2/d"; ks=["rtn3","rtn4","neurons","product","gaus","gptqh8"]
raw={k:np.load(S/f"mem_T_{k}.npz")["rows"] for k in ks+["mirror","rtn2"]}
def get(k,disp,sc): r=raw[k]; r=r[(r[:,1]==disp)&(r[:,2]==sc)]; return {int(x[0]):x for x in r}
T={k:get(k,0 if k=="rtn3" else 1,1.) for k in ks}
def iso(x,y):
    o=np.argsort(x); s=[]
    for i in o:
        s.append([y[i],1.])
        while len(s)>1 and s[-2][0]<s[-1][0]: q=s.pop(); p=s.pop(); s.append([(p[0]*p[1]+q[0]*q[1])/(p[1]+q[1]),p[1]+q[1]])
    f=np.concatenate([[b[0]]*int(b[1]) for b in s]); r=np.empty(len(x)); r[o]=f; return r
print("== attention rows: neurons vs product vs gaus identical?",{k:round(max(abs(T[k][g][5]-T["product"][g][5]) for g in T["product"] if g%2==0),5) for k in ("neurons","gaus","gptqh8")},"; gptqh8 vs rtn3 attention",round(max(abs(T["gptqh8"][g][5]-T["rtn3"][g][5]) for g in T["rtn4"] if g%2==0),5))
g=[x for x in T["rtn4"] if x%2==1]; c=np.array([[T[k][x][5] for k in ks] for x in g]); t=np.array([T["rtn3"][x][14] for x in g])
res=np.array([c[:,i]-iso(t,c[:,i]) for i in range(6)]); C=np.corrcoef(res); print("MLP residuals after monotone curve in t, corr between coders: min",C[np.triu_indices(6,1)].min().round(2),"median",np.median(C[np.triu_indices(6,1)]).round(2),"residual sd",res.std().round(3))
P=np.array([np.polyfit(np.log1p(t),np.log(c[:,i]),1) for i in range(6)]); print("ln c on ln(1+t), slope by coder",P[:,0].round(2)); 
m=np.array(g)//2>=9; cc=np.corrcoef(c[m].T); print("blocks 9 on, corr of c between coders min/median",cc[np.triu_indices(6,1)].min().round(2),np.median(cc[np.triu_indices(6,1)]).round(2))
m=(np.array(g)//2>=9)&(np.array(g)//2<=24); y=c[m]; print("blocks 9 to 24: within",np.sqrt(y.var(1,ddof=1).mean()).round(3),"across",y.mean(1).std(ddof=1).round(3))
print("== noise of c itself: c on held-out quarter of tokens minus c, rms",{k:round(float(np.sqrt(np.mean([(x[5]-x[6])**2 for x in T[k].values()]))),3) for k in ks})
print("== sensitivity of c to the displacement (own stream), rms over groups of c(scale)-c(1)")
for k in ("rtn3","rtn4","gptqh8","neurons","product"):
    b=get(k,0,1.); print(k,{s:round(float(np.sqrt(np.mean([(get(k,0,s)[x][5]-b[x][5])**2 for x in b]))),3) for s in (.5,2.)},"isotropic against common x1:",round(float(np.sqrt(np.mean([(get(k,2,1.)[x][5]-T[k][x][5])**2 for x in get(k,2,1.)]))),3) if get(k,2,1.) else "")
print("== swap"); z=np.load(S/"swap_T_rtn3.npz")
for nm,o in (("attention",0),("MLP",1)):
    s=z["I"][:,0]%2==o; C_=np.stack([z[x][s,5] for x in ("invH","I","H")]); E_=np.stack([z[x][s,8] for x in ("invH","I","H")]); L=np.log(np.clip(C_,1e-3,None)); late=z["I"][s,0]//2>=9
    print(nm,"rms spread c",np.sqrt(C_.var(0,ddof=1).mean()).round(3),"ln c",np.sqrt(L.var(0,ddof=1).mean()).round(2),"ln r2",np.sqrt(np.log(E_).var(0,ddof=1).mean()).round(2),"| blocks 9 on: c",np.sqrt(C_[:,late].var(0,ddof=1).mean()).round(3),"mean c",C_[:,late].mean().round(3),"across groups",C_[:,late].mean(0).std(ddof=1).round(3),"| median c/c(I)",np.median(C_/C_[1],1).round(2),"max range of c in a group",np.ptp(C_,axis=0).max().round(3))
print("== mech: quadratic check. s0 + (s1+s-1-2 s0)/2 against the Gaussian redraw; slope at 0")
for w in "qpd":
    a=np.load(R/f"synth/d/mech_{w}.npz")
    for k in ("neurons","gaus","mirror"):
        s1,h,s0,sm,rot,mv,ga=a[k]; q=(s1+sm-2*s0)/2; print(w,k,"redraw predicted",round(s0+q,3),"measured rot/moved/gauss",rot.round(3),mv.round(3),ga.round(3),"err %",round(100*((s0+q)/ga-1),1),"| s.5 predicted",round(s0+(s1-sm)/4+q/4,3),"measured",h.round(3),"| slope/curv",round(-(s1-sm)/2/q,2))
print("== PA effects over windows, all negative?")
for n in ("T_neurons","T_gptqh8","G_rtn2"):
    a=np.load(S/f"pa_{n}.npz"); K=a["K"]
    for m in ("match_roll","match_window","gauss"): d=(a[m]-K).mean(0)/K.mean()*100; print(n,m,d.round(1),"t",(d.mean()/(d.std(ddof=1)/8**.5)).round(1))
print("binomial P(X>=17|24)",sum(comb(24,i) for i in range(17,25))/2**24,"P(>=15|22)",sum(comb(22,i) for i in range(15,23))/2**22)
print("== energy read vs v3 on same draws"); 
for k,s,e,J in (("rtn2",10.7257,10.7362,11.0153),("rtn3",6.2837,6.6362,5.7627),("rtn4",.8341,.8802,.9342),("gptqh8",2.1065,2.2405,2.3787)): print(k,round(100*(s/J-1),1),round(100*(e/J-1),1))
