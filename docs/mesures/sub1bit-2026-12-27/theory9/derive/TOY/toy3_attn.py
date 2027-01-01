"""Grouped-head causal attention with q,k norms; optional sink at position 0. Coder noise or rounding, pattern free or frozen."""
from common import *
import sys
D=256; NH=8; KV=4; dh=32; T=256; B=32
def heads(x,n): return x.view(B,T,n,dh).transpose(1,2)
def att(P,x,A=None,gam=1.):
    q=rms(heads(x@P[0].T,NH))*gam; k=rms(heads(x@P[1].T,KV)).repeat_interleave(NH//KV,1); v=heads(x@P[2].T,KV).repeat_interleave(NH//KV,1)
    if A is None: z=q@k.transpose(-1,-2)/dh**.5; z=z+torch.triu(torch.full((T,T),-1e9),1); A=z.softmax(-1)
    return (A@v).transpose(1,2).reshape(B,T,-1)@P[3].T,A
def run(name,sink,gam,t2s=(.1,.4,1.)):
    torch.manual_seed(1); h=torch.randn(B,T,D)/D**.5; mu=torch.zeros(D); mu[0]=1; e0=torch.zeros(D); e0[1]=1.; 
    P=[torch.randn(NH*dh,D)/D**.5,torch.randn(KV*dh,D)/D**.5,torch.randn(KV*dh,D)/D**.5,torch.randn(D,NH*dh)/(NH*dh)**.5]
    if sink:
        u=rms(torch.randn(KV,dh)); h=(h+mu)/2**.5; h[:,0]=e0; P[0][:,0]=u.repeat_interleave(NH//KV,0).reshape(-1)*sink/D**.5; P[1][:,1]=u.reshape(-1)*8/D**.5; P[2][:,1]*=.05
    for t2 in t2s:
        d=torch.randn(B,T,D)*(t2/D)**.5; d[:,0]=0; x,y=rms(h),rms(h+d); g,A=att(P,x,None,gam); g1,A1=att(P,y,None,gam); G=g1-g; sl=slice(16,None); f=lambda z:z[:,sl].reshape(-1,D)
        ns=A[:,:,sl,1:].sum(-1),A1[:,:,sl,1:].sum(-1); pr=[float(z[:,:,sl,1:].square().sum()) for z in (A,A1)]; ov=float((A*A1)[:,:,sl,1:].sum())/pr[0]
        gf,_=att(P,y,A,gam); print(f"{name} tau2 {t2} | cos in {1/(1+t2)**.5:.3f} | non-sink mass {float(ns[0].mean()):.3f} -> {float(ns[1].mean()):.3f} | pattern r2 (sum A'^2/sum A^2, non-sink) {pr[1]/pr[0]:.2f} pattern c {ov:.3f} | a {float(f(G).square().sum()/f(g).square().sum()):.2f} |g'|2/|g|2 {float(f(g1).square().sum()/f(g).square().sum()):.2f}")
        for nm in ("q","k","v","o","all","rtn3"):
            q=[w.clone() for w in P]
            if nm=="rtn3": q=[rtn(w,8) for w in P]
            else:
                for l in (["qkvo".index(nm)] if nm!="all" else range(4)): q[l]=q[l]+.05*P[l].square().mean().sqrt()*torch.randn_like(P[l])
            o=[]
            for fr in (0,1):
                a0,Ah=att(q,x,None,gam); e=f(a0-g); e1=f(att(q,y,Ah if fr else None,gam)[0]-(gf if fr else g1)); GG=f((gf if fr else g1)-g)
                m=e.mean(0); c2,r2=cr(e-m,e1-m); gc=f(g)-f(g).mean(0); Q=ridge(gc,e-m); ep0=e-m-gc@Q.T; de=e1-e; ep1=ep0+de-GG@ridge(GG,de).T; c,r=cr(ep0,ep1); o.append(f"centred {c2:.3f}/{r2:.2f} residual {c:.3f}/{r:.2f} kappa {kap(c,r):.2f}")
            print(f"    {nm:4s} free: {o[0]}   | frozen: {o[1]}",flush=True)
run("random, sigma 1",0,1.); run("random, sigma 2",0,2.); run("sink",12.,1.5); run("weak sink",6.,1.5)
