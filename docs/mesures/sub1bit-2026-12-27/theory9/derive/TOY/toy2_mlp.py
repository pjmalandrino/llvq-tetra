"""Gated MLP behind an RMSNorm, random or read-aligned weights; per-matrix memory against the tangent-kernel formulas."""
from common import *
import torch.nn.functional as F
D=256; M=768; n=12000; i=torch.arange(1,D+1).float()
def mlp(p,x): return (F.silu(x@p[0].T)*(x@p[1].T))@p[2].T
def run(name,H,Dv,mu,gain,al):
    h=torch.randn(n,D)*H.sqrt()*(1-mu)**.5; m=torch.zeros(D); m[3]=mu**.5; h=h+m; rd=(H/H.mean())**al
    P=[torch.randn(M,D)*rd.sqrt()/D**.5*gain,torch.randn(M,D)*rd.sqrt()/D**.5,torch.randn(D,M)/M**.5]
    for t2 in (.1,.5,1.5):
        x=rms(h); y=rms(h+torch.randn(n,D)*Dv.sqrt()*t2**.5); g,G=mlp(P,x),mlp(P,y)-mlp(P,x); a=float(G.square().sum()/g.square().sum())
        ph=lambda z:F.silu(z@P[0].T)*(z@P[1].T); ov=lambda u,v:float(((u*v).sum(-1)/u.square().sum(-1)).mean()); n1=ov(x,y); n2=ov(ph(x),ph(y)); form=(2*n2+n1**2*float(k0(n1)))/3; cg=1+float((g*G).sum()/g.square().sum())
        out=[]
        for j,nm in enumerate(("gate","up","down","all","rtn3")):
            q=[w.clone() for w in P]
            if nm=="rtn3": q=[rtn(w,8) for w in P]
            else:
                for l in ([j] if j<3 else [0,1,2]): q[l]=q[l]+.05*P[l].square().mean().sqrt()*torch.randn_like(P[l])
            e0,e1=mlp(q,x)-g,mlp(q,y)-g-G; c,r=cr(e0,e1); e0c=e0-e0.mean(0); e1c=e1-e0.mean(0); c2,r2=cr(e0c,e1c)
            Q=ridge(g-g.mean(0),e0c); ep0=e0c-(g-g.mean(0))@Q.T; de=e1-e0; Qp=ridge(G,de); ep1=ep0+de-G@Qp.T; c3,r3=cr(ep0,ep1); out.append(f"{nm} raw {c:.3f}/{r:.2f} centred {c2:.3f}/{r2:.2f} residual {c3:.3f}/{r3:.2f} k {kap(c3,r3):.2f}")
        print(name,"tau2",t2,f"| n1 {n1:.3f} n2 {n2:.3f} (2n2+n1^2 k0)/3 {form:.3f} own output {cg:.3f} a {a:.3f} lam(all) {(1/cr(*(lambda q:(mlp(q,x)-g,mlp(q,y)-g-G))([w+.05*w.square().mean().sqrt()*torch.randn_like(w) for w in P]))[0]-1)/a:.2f}\n    "+"\n    ".join(out),flush=True)
iso=torch.ones(D)/D; pw=(1/i)/(1/i).sum()
run("random, isotropic stream",iso,iso,0,1.5,0); run("random, power-law stream, iso d",pw,iso,0,1.5,0); run("read-aligned, power-law stream, iso d",pw,iso,0,1.5,1.); run("random, common mean half energy",iso,iso,.5,1.5,0)
