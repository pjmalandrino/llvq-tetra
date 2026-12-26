"""Law 5 from the readable fractions rho_k: remaining share = 1 - sum rho_k K_k / sum K_k, K_k from the map. No constant."""
import numpy as np,mapsall,os
ms={"q":dict(all=.624,no0=.803,mlp=1-.09,z=1.105/1.945,z05=None),"s":dict(all=.849,mlp=1-.14,z=1.432/1.965),"b":{}}
for w,k in (("q","q"),("s","s"),("b","17")):
    if not os.path.exists(f"readable_{w}.npy"): continue
    r=np.load(f"readable_{w}.npy")[:,3]; m,a=mapsall.M[k,"1.0"]; ra,rm=r[::2],r[1::2]
    if len(rm)<len(m): continue
    K=m.sum()+a.sum(); f=lambda i,j:1-((ra*a)[i:].sum()+(rm*m)[j:].sum())/(a[i:].sum()+m[j:].sum())
    print(w,f"rho attn0 {ra[0]:.3f} mlp0 {rm[0]:.3f} | mean attn {ra[1:].mean():.3f} mlp {rm[1:].mean():.3f} | remaining share all {f(0,0):.3f} without attn0 {f(1,0):.3f} | MLP only {1-(rm*m).sum()/m.sum():.3f} | measured",ms[w])
    for rt in ("0.5","0.75","1.5"):
        if (k,rt) in mapsall.M: m2,a2=mapsall.M[k,rt]; print("   rate",rt,"remaining (rho of 1.0 kept)",round(1-((ra*a2).sum()+(rm*m2).sum())/(a2.sum()+m2.sum()),3),"x S",round((a2.sum()+m2.sum())-((ra*a2).sum()+(rm*m2).sum()),3))
