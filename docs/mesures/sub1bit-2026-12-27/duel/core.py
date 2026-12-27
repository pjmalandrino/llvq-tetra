"""Bench of the duel: synth's bench (law.py, geo.py, blib.py imported UNCHANGED), with 32 validation windows, per-window KLs, SmolLM2 (s) and Llama (l). First argument (or SYM): the model.
Differences with synth's: NW 32 instead of 8 (the first 8 are the same windows), groups computed 8 windows at a time, b.kl keeps its per-window values in b.last."""
import os,sys; from pathlib import Path
RUN=Path("/Users/pjmalandrino/llvq-sub1bit-runs"); SY=RUN/"duel"; os.environ.setdefault("DEV","mps"); os.environ["HF_HUB_OFFLINE"]="1"
w=os.environ.get("SYM") or sys.argv[1]; _argv=sys.argv; NW_=int(os.environ.get("NW","32"))
sys.path[:0]=[str(SY),str(RUN/"theory7b/resp"),str(RUN/"randvs")]
import blib
_sp=blib.sb.split_ids
def _ids(i,r,s,c):
    assert s in ("train","validation"),"the test split is closed"
    return _sp(i,r,s,RUN/"cache" if (RUN/"cache"/f"ids_{r[:12]}_{s}.npy").exists() else SY/"cache")
blib.sb.split_ids=_ids
_val=blib.val; blib.val=lambda w,n:_val(w,NW_)
import geo
class B32(blib.Bench):
    def raw(s,M,k,h):
        f=super().raw; return f(M,k,h) if len(h)<=8 else blib.torch.cat([f(M,k,h[i:i+8]) for i in range(0,len(h),8)])
    def kl(s,h):
        g=s.fin(h); o=[]
        for c,lp in zip(blib.chunks(len(g),128),s.lp): lp=lp.float(); o.append((lp.exp()*(lp-(g[c]@s.E.T).log_softmax(-1))).sum(-1))
        s.last=blib.torch.cat(o).cpu().double().numpy().reshape(len(h),-1).mean(1); return float(s.last.mean())
def _setup(w):
    b=B32(w); b.ML=list(range(1,b.N,2)); b.AT=list(range(2,b.N,2)); f=RUN/("synth/d" if w=="d" else "theory7b/resp")/f"s1_{w}.npz"; b.s1=dict(blib.np.load(f)) if f.exists() else None; return b
geo.setup=_setup
sys.argv=["law.py",w,"neurons","1.","PN","duel"]
import law; from law import *
sys.argv=_argv; law.OUT_=SY/"d"; torch.set_grad_enabled(False)
for m_ in (b.m,b.org):
    for x_ in m_.parameters(): x_.requires_grad_(False)
N=b.N; NT=len(b.f); NW=len(b.H[0])
def ip(x,y): return float((x*y)[:,1:].sum(-1).cpu().double().sum())/NT
