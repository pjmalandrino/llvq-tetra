"""The frozen predictor: ln(joint / sum of singles) = (N/55) (A + B sat), sat = damage-weighted mean over the coded groups of |delta|/(|delta|+.2), delta = <e, g+e>/|g|^2 on the original stream. A, B by least squares on the 30 development arms. Rivals: R1 constant factor (geometric mean of the 30), R2 constant factor per class. usage: predict.py [key]"""
import sys,numpy as np; import fitk; from fitk import R,H
def sat(s,f): d=np.abs(f[:,1]-f[:,0]); w=s/s.sum(); return float((w*d/(d+.2)).sum())
D=[]
def ex(s,g):
    k=g[:,0].astype(int); w=s[k]; d=np.abs(g[:,5]-g[:,1]); return dict(S=w.sum(),sat=float((w*d/(d+.2)).sum()/w.sum()),N=len(k)/55)
fitk.feats=ex; D=[d for d in fitk.dev() if d[1]!="rtn2"]; y=np.log([d[3]/d[2]["S"] for d in D]); N=np.array([d[2]["N"] for d in D]); st=np.array([d[2]["sat"] for d in D]); X=np.stack([N,N*st],1); (A,B)=np.linalg.lstsq(X,y,rcond=None)[0]; c0=y.mean(); sd=float(np.std(y-X@[A,B],ddof=2))
print(f"fit on {len(D)} arms: A {A:.4f} B {B:.4f} residual sd of ln {sd:.3f}; constant rival {np.exp(c0):.3f}; constant for the coded-neuron arms {np.exp(np.mean([v for v,d in zip(y,D) if d[1]=='neurons'])):.3f}, for ordinary rounding (rtn3, rtn4) {np.exp(np.mean([v for v,d in zip(y,D) if d[1] in('rtn3','rtn4')])):.3f}")
def show(nm,s,q,e2,k):
    s,q,e2=map(np.asarray,(s,q,e2)); x=sat(s,np.stack([q,e2],1)); n=len(s); l=(n/55)*(A+B*x); print(f"{nm:46s} N {n} S {s.sum():.4f} sat {x:.3f} factor {np.exp(l):.3f} [{np.exp(l-sd):.2f}, {np.exp(l+sd):.2f}] joint {s.sum()*np.exp(l):.4f} | rival constant: joint {s.sum()*np.exp(c0):.4f}")
F=lambda n:np.load(H/f"feat_{n}.npy")
if "key" not in sys.argv:
    a=np.concatenate([np.load(R/f"theory6/split_b_{i}.npy") for i in (0,1)]); a=a[a[:,1]==0]; s=a[np.argsort(a[:,0]),4]; f=F("b_coded"); show("H1 Qwen3-1.7B coded neurons, all groups",s,f[:,1],f[:,2],0); o=slice(1,None,2); show("   secondary: MLP groups only",s[o],f[o,1],f[o,2],0)
    z=np.load(R/"theory7a/singles_PLE_half_product.npz"); s=np.zeros(52); s[1::2]=z["mlp"][:,0]; s[0::2]=z["att"][:,0]; f=F("p_half_product"); show("H2 Pleias products, sequential refit of half",s[1:],f[1:,1],f[1:,2],0)
    for a in ("rtn4","rtn3"): z=np.load(H/f"prtn_{a}.npz"); show(f"H3 Pleias {a}, never run",z["s"][1:],z["f"][1:,0],z["f"][1:,1],0)
else:
    for a in sys.argv[2:]: z=np.load(H/f"key_{a}.npz"); show(f"K {a}",z["s"][1:],z["f"][1:,0],z["f"][1:,1],0)
