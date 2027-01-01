"""Part 2: which two-parameter form fits (Z0, final). Pairs read by collect.py (pairs.csv) plus the card runs whose ppl is only in FINDINGS 111 and 121."""
import numpy as np, csv
from scipy.optimize import least_squares
P={r[0]:(float(r[7]),float(r[8])) for r in csv.reader(open("pairs.csv")) if len(r)>8}
CR=[P[f"CR_b{b}_s0_g512"] for b in ("0.5","0.75","1.0","1.5","2.0")]
ln=np.log; sm=10.744001; ll=9.307
SM=[(ln(a/sm),ln(b/sm)) for a,b in ((136.13,61.15),(63.96,37.74),(41.85,28.98),(23.94,20.14))]
LL=[(ln(37.40/ll),ln(26.85/ll)),(ln(45.38/ll),ln(26.77/ll))]
G={"CR 0.6B neurons, 5 rates (fitted by theory6)":CR,"0.6B other arms FL,N1":[P[k] for k in P if k.startswith("FL_") or k.startswith("ideas/neurons")],
"0.6B products SK,Z0GP":[P["ideas/sink/SK_s0_g512"],P["ideas/sink/SK_s1_g512"],P["Z0GP_Q06_b1.0_g512"]],"0.6B Z0G":[P["Z0G_Q06_b1.0_g512"]],"1.7B Z0G":[P["Z0G_Q17_b1.0_g512"]],
"Pleias Z0G, Z0GP":[P["Z0G_Pleias-350m-Preview_b1.0_g512"],P["Z0GP_PLE_b1.0_g512"]],"SmolLM2 4 rates (card)":SM,"Llama 2 routes (card)":LL}
F={"constant ratio  aZ":(lambda p,z:p[0]*z,[.75]),
"MM  Z/(a+bZ)":(lambda p,z:z/(p[0]+p[1]*z),[1.1,.2]),"Riccati Z/(1+bZ)":(lambda p,z:z/(1+p[0]*z),[.2]),
"power  aZ^g":(lambda p,z:p[0]*z**p[1],[.75,.9]),"linear ratio  Z(a-bZ)":(lambda p,z:z*(p[0]-p[1]*z),[.88,.1]),"log ratio  Z(a-b ln Z)":(lambda p,z:z*(p[0]-p[1]*ln(z)),[.75,.1]),
"exponential  A(1-exp(-kZ))":(lambda p,z:p[0]*(1-np.exp(-p[1]*z)),[3.,.3]),"log  a ln(1+bZ)":(lambda p,z:p[0]*ln(1+p[1]*z),[2.,.5]),"affine  a+bZ":(lambda p,z:p[0]+p[1]*z,[.05,.65]),"ratio plateau  Z(a+b exp(-Z))":(lambda p,z:z*(p[0]+p[1]*np.exp(-z)),[.6,.3])}
def fit(f,p,D): z,y=np.array(D).T; return least_squares(lambda q:ln(np.maximum(f(q,z),1e-9)/y),p).x
def err(f,q,D): z,y=np.array(D).T; return 100*ln(f(q,z)/y)
A=sum(G.values(),[]); O=[d for k,v in G.items() if not k.startswith("CR") for d in v]
print("n all",len(A),"n outside CR",len(O)); print("\nfit on the five CR only, then read on the",len(O),"others (percent, log error)")
print(f"{'form':32s} params | rms CR | rms others | worst | F(.1)/.1 F(4)")
B={}
for k,(f,p) in F.items():
    q=fit(f,p,CR); e=err(f,q,CR); o=err(f,q,O); print(f"{k:32s} {np.round(q,3)} | {np.sqrt((e**2).mean()):.2f} | {np.sqrt((o**2).mean()):.2f} | {o[abs(o).argmax()]:+.1f} | {f(q,np.array([.1]))[0]/.1:.3f} {f(q,np.array([4.]))[0]:.2f}")
print("\nfit on all",len(A)); 
for k,(f,p) in F.items():
    q=fit(f,p,A); e=err(f,q,A); B[k]=q
    # leave one group out
    lo=np.concatenate([err(f,fit(f,p,sum((v for h,v in G.items() if h!=g),[])),G[g]) for g in G])
    print(f"{k:32s} {np.round(q,3)} | rms {np.sqrt((e**2).mean()):.2f} | leave-group-out rms {np.sqrt((lo**2).mean()):.2f} worst {lo[abs(lo).argmax()]:+.1f} | F at .3 .7 1.4 2.5 4:",np.round(f(q,np.array([.3,.7,1.4,2.5,4.])),3))
print("\nMM 1.12, 0.18 on every point (percent):")
f=F["MM  Z/(a+bZ)"][0]
for g,v in G.items(): print(f"  {g:46s}",[f"Z {z:.3f} r {y/z:.3f} err {100*(f([1.12,.18],z)/y-1):+.1f}" for z,y in v])
rng=np.random.default_rng(0); q=[]
for _ in range(2000): D=[A[i] for i in rng.integers(0,len(A),len(A))]; z,y=np.array(D).T; X=np.c_[np.ones(len(z)),1/z]; w=y; b,*_=np.linalg.lstsq(X*w[:,None],np.ones(len(z)),rcond=None); q.append(b[::-1])
print("MM bootstrap over points: a",np.percentile(np.array(q)[:,0],[2.5,50,97.5]).round(3),"b",np.percentile(np.array(q)[:,1],[2.5,50,97.5]).round(3))
