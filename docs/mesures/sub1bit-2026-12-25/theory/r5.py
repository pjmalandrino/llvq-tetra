# R5/R3/R4: balance law on the floor data. KL(b)=C(k)+c D(b)
import csv,numpy as np
from pathlib import Path
R=Path.home()/"llvq-sub1bit-runs/ideas2/floor"; z=np.load(R/"stats.npz"); D={k[2:]:float(z[k]) for k in z.files if k.startswith("D_")}
BW={"s1":1,"s1.6":1.585,"s2":2,"s2.33":2.33,"s2.67":2.67,"s3":3,"s4":4,"tetrak3":.958,"tetrak7":1.458,"tetra":2}
rows=[(b,r) for b in ("0.5","1.0","1.5") for r in csv.DictReader(open(R/f"b{b}/map.csv"))]
allcut={}
for b,r in rows:
    if r["candidate"].startswith("cut"): allcut.setdefault(int(r["block"]),{})[int(r["kept"])]=(float(r["kl"]),float(r["E"]))
if __name__=="__main__":
  for L in sorted(allcut):
    cut=allcut[L]; ks=np.array(sorted(cut)); ck=np.array([cut[k][0] for k in ks]); ce=np.array([cut[k][1] for k in ks])
    e=np.sort(z[f"neuron{L}"])[::-1]; T=lambda k:e[k:].sum()/e.sum(); sT=lambda k:k*e[k-1]/e[k:].sum()
    f=lambda k:np.exp(np.interp(np.log(k),np.log(ks),np.log(ck)))
    def s(k,h=.18): return -(np.log(f(k*np.exp(h)))-np.log(f(k*np.exp(-h))))/(2*h)
    p=np.polyfit(np.log(ce[ks<2900]),np.log(ck[ks<2900]),1)[0]; q=np.polyfit(np.log([T(k) for k in ks if k<2900]),np.log(ce[ks<2900]),1)[0]
    print(f"\nblock {L}: cut-only KL~E^{p:.2f}, E~T^{q:.2f};  k: KLcut, E, T, KL/E, s_KL, s_T", *[f"{k}:{cut[k][0]:.4f},{cut[k][1]:.3f},{T(k):.3f},{cut[k][0]/cut[k][1]:.3f}" for k in ks],sep="\n   ")
    for b in ("0.5","1.0","1.5"):
        rr={r["candidate"]:r for bb,r in rows if bb==b and int(r["block"])==L and not r["candidate"].startswith("cut")}
        if not rr: continue
        out=[]
        for a,r in rr.items():
            if a not in D: continue
            k=int(r["kept"]); c0=f(k) if k<3072 else 0; dk=float(r["kl"])-c0; ec=(np.interp(k,ks,ce) if k<3072 else 0); de=float(r["E"])-ec
            out.append((BW[a],a,k,float(r["kl"]),c0,dk,dk/D[a],de/D[a],dk/de, s(k) if ks[0]<=k<=2300 else np.nan,sT(k) if k<3072 else np.nan))
        cc=[o[6] for o in out if o[1]=="s2"][0]
        print(f" budget {b}: name k KL KLcut KLcode code/D  dE/D  KLcode/dE |s| ratio code/cut, s/(2ln2 b) | predicted KL with c from s2")
        for o in sorted(out): print(f"   {o[1]:8s}{o[2]:5d} {o[3]:.4f} {o[4]:.4f} {o[5]:.4f} {o[6]:.4f} {o[7]:.3f} {o[8]:.3f} | s {o[9]:.2f} sT {o[10]:.2f} | {o[5]/max(o[4],1e-9):.2f} {o[9]/(1.386*o[0]):.2f} | {o[4]+cc*D[o[1]]:.4f}")
