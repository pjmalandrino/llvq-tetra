"""Account of the factor: transport (K0/S') x response (joint/K0) on every arm that has K0; correlations with single-group readings; share of the ledger's answer; attention against MLP; quarters against the whole."""
import numpy as np; import fitk; from fitk import R,H,KD
def ex(s,g):
    k=g[:,0].astype(int); w=s[k]/s[k].sum(); d=g[:,5]-g[:,1]; m=k%2==1; return dict(S=s[k].sum(),d=w@d,dpos=w@np.maximum(d,0),dneg=w@np.maximum(-d,0),lost=w@(g[:,1]**2/g[:,5]),r2=w@g[:,3],e2=w@g[:,5],q=w@g[:,1],lr=w@np.log(1-2*g[:,1]+g[:,5]))
fitk.feats=ex; D=fitk.dev(); K0={}
for m in "qps":
    z=np.load(R/f"theory7b/resp/pb_{m}.npz")
    for k in KD: 
        if k+"_K0" in z.files: K0[m,k]=float(z[k+"_K0"])
for k in ("rtn2","rtn3","rtn4","gptqh8"): K0["q",k]=float(np.load(R/f"synth2/d/pred_T_{k}.npz")["K0"])
rows=[(m,k,f,j,K0[m,k]) for m,k,f,j in D if (m,k) in K0]
print("model arm | S' factor transport response | delta(signed) lost share q2/e2, r2 of the linear part, e2, ln|g^|2/|g|2")
for m,k,f,j,o in rows: print(m,f"{k:8s} {f['S']:.3f} {j/f['S']:.2f} {o/f['S']:.2f} {j/o:.2f} | {f['d']:+.3f} {f['lost']:.2f} {f['r2']:.2f} {f['e2']:.3f} {f['lr']:+.3f}")
U=[r for r in rows if r[1]!="rtn2"]; from scipy.stats import spearmanr
for nm,y in (("factor",[j/f["S"] for _,_,f,j,_ in U]),("transport",[o/f["S"] for _,_,f,j,o in U]),("response",[j/o for _,_,f,j,o in U])):
    print("Spearman of",nm,len(U),"arms with",{n:round(float(spearmanr(y,[abs(f[n]) if n=="absd" else f[n] for _,_,f,_,_ in U])[0]),2) for n in ("S","d","dpos","dneg","lost","r2","e2","q","lr")},"|d|",round(float(spearmanr(y,[abs(f["d"]) for _,_,f,_,_ in U])[0]),2))
print("ledger: fresh / S', answer / fresh")
for m,k in (("q","neurons"),("q","product"),("q","mirror"),("p","neurons"),("p","product")):
    z=np.load(R/f"synth/d/stepA_{m}_{k}.npz"); s=np.load(R/f"theory7b/resp/s1_{m}.npz"); S=s["K_"+k][1::2].sum()+s["at"][2::2].sum(); f,r=z["T_f"],z["T_r"]; a=slice(0,None,2); b=slice(1,None,2); n=len(f); th=lambda v:[round(float(v[i*n//3:(i+1)*n//3].sum()),3) for i in range(3)]
    print(m,k,"fresh/S'",round(f.sum()/S,2),"answer/fresh",round(r.sum()/f.sum(),2),"| attention",round(r[a].sum()/f[a].sum(),2),"MLP",round(r[b].sum()/f[b].sum(),2),"| fresh by depth third",th(f),"answer",th(r))
q=np.array([(np.log(np.load(R/f"theory7b/resp/pb_{m}.npz")[k+"_q"][:,0].sum()/np.load(R/f"theory7b/resp/pb_{m}.npz")[k+"_q"][:,1].sum()),np.log(j/f["S"])) for m,k,f,j in D if (m,k) in K0 and m in "qps" and k in KD])
print("quarters: median ln factor",np.median(q[:,0]).round(3),"whole",np.median(q[:,1]).round(3),"ratio of sums",round(q[:,1].sum()/q[:,0].sum(),2))
