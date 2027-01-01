# final-state error vectors of the singles against the joints. usage: vecs.py w...
from readout import *
for w in sys.argv[1:]:
    z=np.load(HERE/f"joint_{w}.npz"); v=np.load(HERE/f"vec_{w}_0.npz"); f=torch.from_numpy(z["f"]).float(); E=head(w).float(); lu=unigram(w,len(E)); D=torch.from_numpy(v["v0"]).float(); s=np.load(HERE/f"split_{w}_0.npy"); s=s[s[:,1]==0]
    for sel,ix in (("all",slice(None)),("mlp",slice(1,None,2)),("attn",slice(0,None,2))):
        d=D[ix].sum(0); en=lambda x:float((x-x.mean(0)).square().sum()); Wc=en(f); no=sum(en(x) for x in D[ix])/Wc; k,l,q=meas(f,f+d,E,lu); qs=s[ix][:,6].sum()
        o=f"{w} {sel:4s} sum of vectors: E {en(d)/Wc:.3f} (no cross terms {no:.3f}) KL {k:.3f} lamF {l:.3f} Q {q:.3f} (sum of singles' Q {qs:.3f})"
        for t in ("real","src"):
            g=torch.from_numpy(z[f"{sel}_{t}"]).float(); j=g-f; k2,l2,q2=meas(f,g,E,lu); cs=float(((j-j.mean(0))*(d-d.mean(0))).sum())/(en(j)*en(d))**.5
            o+=f" | {t}: E {en(j)/Wc:.3f} KL {k2:.3f} Q {q2:.3f}; Q(sum)/Q {q/q2:.2f}, sumQ/Q {qs/q2:.2f}, cosine {cs:.2f}"
        print(o,flush=True)
