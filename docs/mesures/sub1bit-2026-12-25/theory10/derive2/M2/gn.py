"""Own curvature of each group at the assembled HAND, 2 price windows, CPU. A group's own error is scaled by (1 - t) at its output (fdcheck.py's path, h fixed at .2).
Second derivative of KL in t = GN (variance under q of the logit velocity) + NL (rest, by difference). Second-order fall = R - (GN + NL)/2."""
from m2 import *
n0,n1=int(sys.argv[1]),int(sys.argv[2]); X=torch.from_numpy(pr[n0:n1]); REF=refs(X); install(); H=codes_hand(); hh=.2; O=np.zeros((NB,3,n1-n0,3))
@torch.no_grad()
def var(f0,fu):
    s=0.
    for a in range(0,T-1,256):
        q=(f0[a:min(a+256,T-1)]@head.T).softmax(-1); u=fu[a:min(a+256,T-1)]@head.T; s+=float(((q*u*u).sum(-1)-(q*u).sum(-1)**2).double().sum())
    return s/(T-1)
for i in range(n1-n0):
    tr=[]; f0=run(H,emb(X[i:i+1]),0,tr); k0=kl1(f0,REF[i])
    for L,b in enumerate(org.layers):
        for q,g in enumerate(KINDS):
            w={**H[L],**pick(ORIG[L],g)}; x=tr[L]; F_=[]
            with torch.no_grad():
                with Put(b,H[L]): a=att(b,x); mid=x+a; m=mlp(b,mid)
                with Put(b,w): d=(a-att(b,x)) if q<2 else m-mlp(b,mid)
                for t in (hh,-hh):
                    if q<2:
                        with Put(b,H[L]): y=x+a-t*d; y=y+mlp(b,y)
                    else: y=mid+m-t*d
                    F_.append(run(H,st(b,y),L+1))
            kp,km=(kl1(f,REF[i]) for f in F_); O[L,q,i]=((km-kp)/(2*hh),(kp+km-2*k0)/hh**2,var(f0[0],(F_[0]-F_[1])[0]/(2*hh)))
    np.savez(OUTD/f"gn_{n0}_{n1}.npz",O=O); say("window",i,O[:,:,i].sum(0))
