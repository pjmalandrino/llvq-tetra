"""Context retention at the final normalised state: u = mean + w; error D; lam = 1 - <w_hat, w>/<w,w> (global regression), rest = energy of D outside w direction."""
import torch,numpy as np,sys
for w_ in sys.argv[1:]:
    S=torch.load(f"final_{w_}.pt"); u=S["f0"]; w=u-u.mean(0); W=w.square().sum(); N=S["D1.0"].shape[0]
    def lam(D): D=D.float(); D=D-D.mean(0); return float(-(D*w).sum()/W), float(D.square().sum()/W)
    print(w_,"context share of the state's energy",float(W/u.square().sum()))
    for t in ("0.25","1.0"):
        L=np.array([lam(S["D"+t][k]) for k in range(N)])
        for nm,i in (("all",np.arange(N)),("mlp",np.arange(1,N,2)),("attn",np.arange(0,N,2))):
            l=L[i,0]; j=lam(S[f"J{t}{nm}true"]); f=lam(S[f"J{t}{nm}frozen"])
            print(f" t {t} {nm:4s} sum lam {l.sum():.3f} 1-prod {1-np.prod(1-l):.3f} joint {j[0]:.3f} frozen {f[0]:.3f} | energy: sum {L[i,1].sum():.3f} joint {j[1]:.3f} frozen {f[1]:.3f} | 2lam/energy singles {2*l.sum()/L[i,1].sum():.2f} joint {2*j[0]/j[1]:.2f}")
