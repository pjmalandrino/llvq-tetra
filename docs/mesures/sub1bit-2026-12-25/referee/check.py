"""Referee's checks on existing result files only. No model run. stdout -> check.log"""
import sys,csv,re,glob,itertools,numpy as np
from math import log
from pathlib import Path
R=Path.home()/"llvq-sub1bit-runs"
sys.path.insert(0,str(R/"theory2")); from maps import M,rd,g
F={"q":11.81764,"s":10.744,"l":9.307}
# ---------- claim 6
# (family, rate): Z0 ppl, block-stage ppl, final ppl (56 steps a block + 512 global), exact rate
P={("q",.5):(91.155698,94.307,48.7155,.4996),("q",.75):(52.827345,49.8606,33.5662,.7499),("q",1.0):(35.667167,34.2547,26.4697,.9999),("q",1.5):(22.567114,21.6259,19.3316,1.4997),
   ("s",.5):(131.635065,136.13,61.15,.496),("s",.75):(69.909333,63.96,37.74,.7477),("s",1.0):(44.990588,41.85,28.98,.9963),("s",1.5):(25.558378,23.94,20.14,1.4966),("l",1.0):(37.40,45.38,26.77,.9999)}
k=list(P); ex=lambda i:np.array([log(P[a][i]/F[a[0]]) for a in k]); Z,T,Y=ex(0),ex(1),ex(2); rate=np.array([P[a][3] for a in k])
S=[]
for a in k:
    if a[0]=="l":
        fl=lambda d:next(iter(glob.glob(str(R/f"cuda_port/maps/llama/{d}/**/map.csv"),recursive=True)),""); m,t=g(rd(fl("full")),rd(fl("first")),16)
    else: m,t=M[a[0],str(a[1])]
    S.append(m.sum()+t.sum())
S=np.array(S); fam=np.array([a[0] for a in k])
print("CLAIM 6. point, S, Z0, T, final, final/Z0, final/T, final/S, share of (Z0-final) in Z0")
for i,a in enumerate(k): print(a,*(f"{v:.3f}" for v in (S[i],Z[i],T[i],Y[i],Y[i]/Z[i],Y[i]/T[i],Y[i]/S[i])))
def cv(x): x=np.array(x); return x.std(ddof=1)/x.mean()
print("sd/mean of final/Z0 %.3f  final/T %.3f  final/S %.3f"%(cv(Y/Z),cv(Y/T),cv(Y/S)))
# leave one family out, one constant (geometric) and power law
def lofo(x,power):
    e=[]
    for f in "qsl":
        tr=fam!=f; te=~tr
        b=np.polyfit(np.log(x[tr]),np.log(Y[tr]),1) if power else (1.0,np.mean(np.log(Y[tr]/x[tr])))
        e+=list(np.log(Y[te])-(b[0]*np.log(x[te])+b[1]))
    e=np.array(e); return np.sqrt((e**2).mean()),abs(e).max()
for n,x in (("Z0",Z),("S",S),("rate only 1/r",1/rate)):
    print(f"leave-one-family-out, {n:14s} constant: rms %.3f max %.3f | power: rms %.3f max %.3f"%(*lofo(x,0),*lofo(x,1)))
print("larger budget, same model, about 1.0 b/w: final/Z0 = %.3f (896 steps + 2,048 global, CN_s0, no stored state; Z0 at 0.9999 b/w)"%(log(22.830459/F["q"])/Z[2]), " final/T for CN_s0 %.3f, law .755T^.882 gives %.3f for %.3f"%(log(22.830459/F["q"])/log(31.006548/F["q"]),.755*log(31.006548/F["q"])**.882,log(22.830459/F["q"])))
print("other container/recipe, final/T:",{n:round(log(b/F["q"])/log(a/F["q"]),3) for n,a,b in (("SK_s0",55.2507,34.9518),("SK_s1",52.2653,34.0419),("N1_s0",40.0807,28.8336),("N1_s1",38.4294,28.3694),("CM_s0 big",43.4631,28.1347),("CN_s1 big",29.9486,22.8496))})
E0={"q":1.945,"s":1.965}
for f,i in (("q",2),("s",6)): print(f"share of the pipeline's recovery already in Z0, {f}: (E0-Z0)/(E0-final) = %.2f"%((E0[f]-Z[i])/(E0[f]-Y[i])))
# ---------- claim 3
print("\nCLAIM 3, coded rows, chosen containers, first position as restored in the maps")
for w,key in (("q",("q","1.0")),("s",("s","1.0")),("b",("17","1.0"))):
    z=np.load(R/f"theory4b/prof_{w}.npz"); K=z["K"][0]/z["D"]; s=z["share"]; m,a=M[key]; n=len(m); E=np.full(2*n,np.nan)
    p={"q":R/"carto/Qwen3-0.6B-Base@da87bfb6/map.csv","s":R/"cuda_port/maps/smol/full/map.csv","b":R/"carto/Qwen3-1.7B-Base@ea980cb0/map.csv"}[w]
    for q in csv.DictReader(open(p)):
        if q["kind"]=="coded" and ((q["group"]=="attn" and q["candidate"]=="product") or (q["group"]=="mlp" and "neur" in q["candidate"])): E[2*int(q["block"])+(q["group"]=="mlp")]=float(q["E"])
    y=np.empty(2*n); y[::2]=a; y[1::2]=m; rk=lambda x:np.argsort(np.argsort(x)); sp=lambda x,y:np.corrcoef(rk(x),rk(y))[0,1]; pr=1.65*K*E*s; A=np.arange(0,2*n,2); B=A+1
    r=np.log(y/pr); body=np.arange(2*n)<2*(n-4)
    print(w,"Spearman(KL, c k E s) all %.2f attn %.2f mlp %.2f | body only attn %.2f mlp %.2f | E alone: attn %.2f mlp %.2f | k alone: attn %.2f mlp %.2f | within factor 1.5: %.0f %% | sum pred/meas %.2f"%(sp(pr,y),sp(pr[A],y[A]),sp(pr[B],y[B]),sp(pr[A[:-4]],y[A[:-4]]),sp(pr[B[:-4]],y[B[:-4]]),sp(E[A],y[A]),sp(E[B],y[B]),sp(K[A],y[A]),sp(K[B],y[B]),100*np.mean(abs(r)<log(1.5)),pr.sum()/y.sum()))
# ---------- claim 4
print("\nCLAIM 4, Fisher frame (the frame of the 'two thirds'), t = 1")
for w in "qsb":
    z=np.load(R/f"theory4b/chan2_{w}.npz"); nm=list(z["names"]); N=sum(x.startswith("s1.0_") for x in nm); l=z["lam"][N:2*N,0]
    for gk,i in (("all",slice(None)),("mlp",slice(1,None,2)),("attn",slice(0,None,2))):
        j=nm.index(f"J1.0{gk}true"); pq=1-np.prod(1-l[i]); print(w,gk,"lambda_unigram from product %.3f, joint %.3f, product/joint %.2f | share along %.2f | quad/KL %.2f | along-direction loss over the TRUE KL %.2f"%(pq,z["lam"][j,0],pq/z["lam"][j,0],z["along"][j,0]/z["q"][j,1],z["q"][j,1]/z["q"][j,0],z["along"][j,0]/z["q"][j,0]))
    if "REPAIRED" in nm: j=nm.index("REPAIRED"); print(w,"REPAIRED share along %.2f"%(z["along"][j,0]/z["q"][j,1]))
z=np.load(R/"theory4b/chan3_q.npz"); nm=list(z["names"])
for x in ("J1.0alltrue","REPAIRED"): j=nm.index(x); print("0.6B control",x,"uni, self, random other token's logits:",(z["along"][j]/z["q"][j,1]).round(2))
