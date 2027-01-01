"""E0/S from the singles' measured context loss lambda_k and the original's Phi: Phi(1-prod(1-lam_k)) / sum Phi(lam_k). No constant. Post hoc on three models."""
import torch,numpy as np
q0={}
for w in "qsb":
    S=torch.load(f"final_{w}.pt"); u=S["f0"]; c=u-u.mean(0); W=c.square().sum(); N=S["D1.0"].shape[0]; z=np.load(f"phi_{w}.npz"); f=lambda x:np.interp(x,np.r_[0,z["lam"]],np.r_[0,z["phi"][1]]); lm=lambda D:float(-((D.float()-D.float().mean(0))*c).sum()/W)
    l=np.array([lm(S["D1.0"][k]) for k in range(N)]); h=np.load(f"chan2_{w}.npz"); K=h["q"][N:2*N,0]; nm=list(h["names"])
    for g,i in (("all",np.arange(N)),("mlp",np.arange(1,N,2)),("attn",np.arange(0,N,2))):
        p=1-np.prod(1-l[i]); j=lm(S[f"J1.0{g}true"]); kj=h["q"][nm.index(f"J1.0{g}true"),0]
        print(w,g,f"lambda product {p:.3f} joint {j:.3f} | E0/S predicted {f(p)/f(np.maximum(l[i],0)).sum():.2f} (with the joint's own lambda {f(j)/f(np.maximum(l[i],0)).sum():.2f}) measured {kj/K[i].sum():.2f} | cost against an isotropic turn: singles {K[i].sum()/f(np.maximum(l[i],0)).sum():.2f} joint {kj/f(j):.2f}")
