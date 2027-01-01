import csv,numpy as np
from unit import MP
import mapsall
for w,k in (("q","q"),("s","s"),("b","17")):
    z=np.load(f"prof_{w}.npz"); K=z["K"][0]/z["D"]; s=z["share"]; n=len(s)//2; E=np.full(2*n,np.nan)
    for q in csv.DictReader(open(MP[w])):
        if q["kind"]=="coded" and ((q["group"]=="attn" and q["candidate"]=="product") or (q["group"]=="mlp" and "neur" in q["candidate"])): E[2*int(q["block"])+(q["group"]=="mlp")]=float(q["E"])
    m,a=mapsall.M[k,"1.0"]; Y=np.empty(2*n); Y[::2]=a; Y[1::2]=m; D=E*s; r=np.log(Y/(D*K))
    ph=np.load(f"phi_{w}.npz")
    print(w,f"sum of D {D.sum():.2f} (without block-0 attention {D[1:].sum():.2f}) | mean k {np.average(K,weights=D):.2f} body {K[:int(1.5*n)].mean():.2f} last {K[-1]:.2f} | sum kD {(K*D).sum():.2f} | S {Y.sum():.3f} S/sum kD {Y.sum()/(K*D).sum():.2f} median c {np.exp(np.median(r)):.2f} sd {r.std():.2f} | 1.65 sum kD = {1.65*(K*D).sum():.2f} | mean E {E.mean():.3f} attn {E[::2].mean():.3f} mlp {E[1::2].mean():.3f}")
