import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory5")
from an import *
w="q"; T=2048; org=start(w); a=start(w); b=start(w); sb.load_recon(a,R/"CN_s0/recon"); sb.load_recon(b,R/"CN_s0_g2048/recon"); X=torch.stack(val(w,20)[::2]); P=pe_(org,T); E=org.embed_tokens.weight.data; lu=unigram(w,len(E)); IX=torch.arange(1,T-1,8); yy=X[:,IX+1].reshape(-1).long()
A={k:v.clone() for k,v in a.named_parameters()}; B=dict(b.named_parameters()); say("changed tensors",sum(not torch.equal(A[k],B[k]) for k in A),"parameters",sum(p.numel() for p in A.values()))
def fw(m):
    o=[]
    for x in X.split(2):
        h=m.embed_tokens(x)
        for l in m.layers: h=l(h,attention_mask=None,position_embeddings=P)
        o.append(m.norm(h)[:,IX])
    return torch.cat(o).reshape(-1,E.shape[1])
f=fw(org); g=torch.Generator().manual_seed(0)
def rp(nm): s=state(f,fw(a),yy,E,lu); say(nm,"KL %.3f lam %.3f L %.3f N %.3f"%(s["KL"],s["lamX"],s["KL"]-s["rest"],s["rest"]))
for s in (0,.5,1,1.5,-1):
    for k,p in a.named_parameters(): p.data=A[k]+s*(B[k]-A[k])
    rp(f"s={s}")
for k,p in a.named_parameters():
    x,z=A[k],B[k]
    if torch.equal(x,z): p.data=x.clone(); continue
    if x.dim()==1: r=z/torch.where(x==0,torch.ones_like(x),x); p.data=x*r[torch.randperm(len(r),generator=g)]; continue
    ok=(x.abs()>1e-9)&(z.abs()>1e-9); r=torch.where(ok,(z/torch.where(ok,x,torch.ones_like(x))).abs().clamp_min(1e-6).log(),0*x); c=ok.float(); ra=torch.zeros(x.shape[0]); rb=torch.zeros(x.shape[1])
    for _ in range(20): ra=((r-rb)*c).sum(1)/c.sum(1).clamp_min(1); rb=((r-ra[:,None])*c).sum(0)/c.sum(0).clamp_min(1)
    ia=torch.nonzero(c.sum(1)>0)[:,0]; ib=torch.nonzero(c.sum(0)>0)[:,0]; ra[ia]=ra[ia[torch.randperm(len(ia),generator=g)]]; rb[ib]=rb[ib[torch.randperm(len(ib),generator=g)]]; p.data=x*(ra[:,None]+rb).exp()
rp("permuted")
