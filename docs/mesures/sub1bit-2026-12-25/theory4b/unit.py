"""Law 3 with the measured sensitivity k_l of the original model in place of 1. Maps' median-window KL against E*share and E*share*k."""
import csv,numpy as np,os
from pathlib import Path
R=Path.home()/"llvq-sub1bit-runs"; MP={"q":R/"carto/Qwen3-0.6B-Base@da87bfb6/map.csv","s":R/"cuda_port/maps/smol/full/map.csv","b":R/"carto/Qwen3-1.7B-Base@ea980cb0/map.csv"}
allv={}
for w,p in MP.items():
    if not os.path.exists(f"prof_{w}.npz"): continue
    z=np.load(f"prof_{w}.npz"); K=z["K"]/z["D"]; s=z["share"]; n=len(s)//2
    for kind in("float","coded"):
        rows=[(2*int(q["block"])+(q["group"]=="mlp"),float(q["E"]),float(np.median([float(v) for v in q["kl_windows"].split()]))) for q in csv.DictReader(open(p)) if q["kind"]==kind and ((q["group"]=="attn" and q["candidate"]=="product") or (q["group"]=="mlp" and "neur" in q["candidate"]))]
        k,E,y=(np.array(v) for v in zip(*rows)); k=k.astype(int); D=E*s[k]
        for nm,c in (("1",np.ones(2*n)),("iso",K[0]),("nat",K[1]),("sqrt",np.sqrt(K[0]*K[1]))):
            r=np.log(y/(D*c[k])); body=k<2*(n-4)
            allv.setdefault((kind,nm),[]).append((r,body)); print(w,kind,nm,"ratio med",np.exp(np.median(r[body])).round(2),"sd",r[body].std().round(2),"| last 4 med",np.exp(np.median(r[~body])).round(2),"sd",r[~body].std().round(2),"| sumKL/pred",(y.sum()/(D*c[k]).sum()).round(2))
for q,v in allv.items():
    r=np.concatenate([a for a,_ in v]); b=np.concatenate([a for _,a in v]); print("ALL",q,"body med",np.exp(np.median(r[b])).round(2),"sd",r[b].std().round(2),"| with last 4: med",np.exp(np.median(r)).round(2),"sd",r.std().round(2),"last4 med",np.exp(np.median(r[~b])).round(2))
