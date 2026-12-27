"""LAW V2.  d_1=0;  d_(k+1) = d_k + G_k(d_k) + f_k - Q'_k G_k(d_k).   No noise term, no fitted number, no assembled pass.
f_k: the coded group's error alone, original stream (as v1). Q'_k (D x D, ridge, held-out choice): regression of the coded group's EXTRA ANSWER r = [g^(h+d)-g^(h)] - [g(h+d)-g(h)] on the
original's answer G = g(h+d)-g(h), the group alone on 32 train windows, displaced by the error d the law itself predicts there (self-consistent probe).
Against T6: v2 reads the coded group on displaced streams, which the single-group record does not contain."""
import sys; from lab import *
def fit2(kind,save=True):
    fn=FD/f"v2_{w}_{kind}.pt"
    if fn.exists(): return torch.load(fn,map_location=DEV)
    h=b.org.embed_tokens(X); d=torch.zeros_like(h); out={}; first=True
    for k in range(N):
        ob=lambda y:bat(lambda x:b.raw(b.org,k,x),y); g=ob(h)
        if b.amp[k]==0: d=z0(d+ob(h+d)-g); h=h+g; continue
        c=coder(k); e0=c(h)-g
        if first: d=z0(d+ob(h+d)-g+e0); h=h+g; first=False; continue
        q=h.norm(dim=-1,keepdim=True); G=ob(h+d)-g; r=c(h+d)-g-G-e0; u,v=flat(G/q),flat(r/q); Z,res,r2=ridge(u,v); g2=float(u.square().sum())
        out[k]=dict(Q=-Z,r2=r2,q=-float((u*v).sum())/g2,s2=float(v.square().sum())/g2); d=z0(d+G+e0+G@Z.T); h=h+g
    if save: torch.save(out,fn)
    return out
def step2(k,x,P,on=True):
    H=b.H[k]; G=b.raw(b.org,k,H+x)-(b.H[k+1]-H); y=x+G
    if on and b.amp[k]!=0: y=y+fr(k)-(G@P[k]["Q"].T if k in P else 0)
    return z0(y)
def stream2(P):
    d=[torch.zeros_like(b.H[0])]
    for k in range(N): d.append(step2(k,d[-1],P))
    return d
