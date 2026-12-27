"""Shared bench of synth. usage inside a script: from core import *  after setting sys.argv=[script,model,...]. Model q (0.6B), p (Pleias), d (Danube, untied head).
law.py of randvs is imported UNCHANGED; only the tables it reads are extended for d. Nothing is written outside synth/."""
import os,sys; from pathlib import Path
RUN=Path("/Users/pjmalandrino/llvq-sub1bit-runs"); SY=RUN/"synth2"; os.environ.setdefault("DEV","mps"); os.environ["HF_HUB_OFFLINE"]="1"
w=os.environ.get("SYM") or sys.argv[1]; _argv=sys.argv
sys.path[:0]=[str(SY),str(RUN/"theory7b/resp"),str(RUN/"randvs")]
import blib
DID=("h2oai/h2o-danube3-500m-base","0ac6d9d2999a15761bf1cb03d480a1f8e2c845a6")
if w=="d":
    blib.MODELS["d"]=DID; blib.W7["d"]=SY/"w/DAN"; blib.O=SY/"d"
    _sp=blib.sb.split_ids; blib.sb.split_ids=lambda i,r,s,c:_sp(i,r,s,SY/"cache" if r==DID[1] else c)
    _lm=blib.cy.load_model
    def _ld(i,r):
        from safetensors import safe_open
        m=_lm(i,r)
        with safe_open(blib.ch.shards(i,r)[0],"pt") as f: E=f.get_tensor("lm_head.weight").float()
        m.lm_head=blib.torch.nn.Linear(E.shape[1],E.shape[0],bias=False); m.lm_head.weight.data=E; return m
    blib.cy.load_model=_ld
sys.argv=["law.py",w,"neurons","1.","PN","synth"]
import law; from law import *
sys.argv=_argv; law.OUT_=SY/"d"; torch.set_grad_enabled(False)
for m_ in (b.m,b.org):
    for x_ in m_.parameters(): x_.requires_grad_(False)
N=b.N; NT=len(b.f); NW=len(b.H[0])
def ip(x,y): return float((x*y)[:,1:].sum(-1).cpu().double().sum())/NT
def ipw(x,y): return (x*y)[:,1:].sum((1,2)).cpu().double().numpy()/NT*NW
def vjp(fn,x,v,bs=4):
    o=[]
    for i in range(0,len(x),bs):
        with torch.enable_grad(): y=x[i:i+bs].detach().requires_grad_(True); z=(fn(y)*v[i:i+bs]).sum()
        o.append(torch.autograd.grad(z,y)[0])
    return torch.cat(o)
def nodes(q): x,wt=np.polynomial.legendre.leggauss(q); return list(zip(((x+1)/2).tolist(),(wt/2).tolist()))
def gkl(h):
    """gradient of KL(original || state h) with respect to h, times number of tokens"""
    g=b.fin(h); v=[]
    for c,lp in zip(chunks(NT,128),b.lp): v.append(((g[c]@b.E.T).softmax(-1)-lp.float().exp())@b.E)
    return vjp(lambda x:b.org.norm(x)[:,b.ix],h,torch.cat(v).reshape(NW,len(b.ix),-1))
def avgkl(x0,x1,q=8): return sum(c*gkl(x0+t*(x1-x0)) for t,c in nodes(q))
def avgjt(fn,x0,x1,l,q=8): return sum(c*vjp(fn,x0+t*(x1-x0),l) for t,c in nodes(q))
