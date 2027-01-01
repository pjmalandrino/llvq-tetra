"""Which composition: random gated MLP and attention against 1/(1+t). Exponent p in c = (1+t)^-p."""
import io,contextlib; from common import *
import torch.nn.functional as F
exec(open("toy3_attn.py").read().split("def run")[0])
for t in (.03,.1,.3,1.,2.):
    x=torch.randn(8000,D); y=x+t**.5*torch.randn(8000,D); x,y=rms(x),rms(y); M=3*D; G,U,Dn=torch.randn(M,D)/D**.5*1.5,torch.randn(M,D)/D**.5,torch.randn(D,M)/M**.5; f=lambda G,U,Dn,x:(F.silu(x@G.T)*(x@U.T))@Dn.T
    q=[w+.05*w.std()*torch.randn_like(w) for w in (G,U,Dn)]; c,r=cr(f(*q,x)-f(G,U,Dn,x),f(*q,y)-f(G,U,Dn,y)); o=[f"MLP c {c:.3f} r2 {r:.2f} 1/(1+t) {1/(1+t):.3f} p {-math.log(c)/math.log(1+t):.2f}"]
    for g in (.7,1.,1.5,2.):
        h=torch.randn(B,T,D); P=[torch.randn(NH*dh,D),torch.randn(KV*dh,D),torch.randn(KV*dh,D),torch.randn(D,NH*dh)]; k=[w+.05*torch.randn_like(w) for w in P]; a,b=rms(h),rms(h+t**.5*torch.randn_like(h)); e=[(att(k,z,None,g)[0]-att(P,z,None,g)[0])[:,32:] for z in (a,b)]; c,r=cr(*e); o.append(f"attn sigma^2 {g*g:.2f} c {c:.3f} r2 {r:.2f} p {-math.log(c)/math.log(1+t):.2f} (small-turn 1+sigma^2 = {1+g*g:.2f})")
    print("t",t,"|"," | ".join(o),flush=True)
