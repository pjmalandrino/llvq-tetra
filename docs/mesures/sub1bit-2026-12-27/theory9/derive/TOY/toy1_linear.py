"""Linear projection reading a normalised (or raw) stream; coder S. toy + formula."""
from common import *
D=512; n=4000; i=torch.arange(1,D+1).float(); H=1/i; H=H/H.sum(); W=torch.randn(D,D)*(H**.5)       # W trained-like: reads the directions of large energy
lam=.01*H.mean(); Ss={"iso":torch.ones(D),"invH(GPTQ)":1/(H+lam),"follows W'W":H.clone()}
h=torch.randn(n,D)*H.sqrt(); say=print
say("norm | d spectrum | coder | tau2 | c  r2  kappa | formula c=1/s r2=(1+k tau2)/s^2, k=(trSD/trD)/(trSH/trH) | a, lam=(1/c-1)/a, 1/(2w)")
for norm in (1,0):
  for ds,Dv in {"iso":torch.ones(D)/D,"i^-.5":i**-.5/(i**-.5).sum(),"as h":H}.items():
    for t2 in (.1,.7):
      d=torch.randn(n,D)*Dv.sqrt()*t2**.5; f=(lambda x:rms(x)) if norm else (lambda x:x*D**.5); x,y=f(h),f(h+d)
      g,G=x@W.T,(y-x)@W.T; a=float(G.square().sum()/g.square().sum())
      for nm,S in Ss.items():
        dl=torch.randn(D,D)*S.sqrt(); c,r=cr(x@dl.T,y@dl.T); s2=1+t2 if norm else 1.; k=float((S*Dv).sum()/(S*H).sum()); w=float((H*Dv).sum()/(H*H).sum())
        say(norm,ds,nm,t2,"|",*(round(v,3) for v in (c,r,kap(c,r) if norm else float('nan'))),"|",*(round(v,3) for v in (s2**-.5,(1+k*t2)/s2,k)),"|",*(round(v,3) for v in (a,(1/c-1)/a,1/(2*w))))
