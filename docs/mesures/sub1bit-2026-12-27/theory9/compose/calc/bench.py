"""CPU bench of theory9/compose. 0.6B, 2 threads, WikiText-2 TRAIN only. Calibration: the 32 windows of synth2 (seed 11, permutation[:32]); evaluation: windows [32:36] of the same permutation (held out from every coder), 1,024 tokens, KL at positions 1::4, first position restored in the stream as synth2 does.
synth2's code is reimplemented here in small, nothing is imported from its bench (it would load on the GPU)."""
import os,sys,time; from pathlib import Path
for v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS"): os.environ[v]="2"
os.environ["HF_HUB_OFFLINE"]="1"; os.environ["DEV"]="cpu"; sys.dont_write_bytecode=True
RUN=Path("/Users/pjmalandrino/llvq-sub1bit-runs"); HERE=RUN/"theory9/compose/calc"; sys.path.insert(0,str(RUN/"theory5"))
import numpy as np, torch
from lib import *                      # start, val, sb, cy, ch, MODELS, pe_, R
torch.set_num_threads(2); torch.set_grad_enabled(False)
from safetensors.torch import load_file
import floor
T=1024; t0=time.time(); PATH=ch.PATHS; ATT="qkvo"
def say(*a): print(f"[{time.time()-t0:6.0f}]",*a,flush=True)
def train(w,a,b,seed=11):
    cal=sb.grid(sb.split_ids(*MODELS[w],"train",R/"cache"),2048); p=np.random.default_rng(seed).permutation(len(cal))[a:b]
    return torch.stack([torch.from_numpy(np.asarray(cal[i][:T]).copy()) for i in p]).long()
STEP={2:1.596,3:1.224,4:.9957,8:.586,16:.3352}
def rtn(W,n):                          # synth2/bench2.py, copied
    r=W.square().mean(1,keepdim=True).sqrt(); best=None
    for g in torch.linspace(.4,3,60).tolist():
        s=STEP[n]*g*r; Q=(torch.clamp(torch.floor(W/s),-(n//2),n//2-1)+.5)*s; e=(W-Q).square().sum(1,keepdim=True)
        if best is None: best=[e,Q]
        else: u=e<best[0]; best=[torch.where(u,e,best[0]),torch.where(u,Q,best[1])]
    return best[1]
class Net:
    def __init__(s,w,X):
        s.m=start(w); s.w=w; s.X=X; s.n=len(s.m.layers); s.N=2*s.n; s.P=pe_(s.m,T); s.E=s.m.lm_head.weight.data if hasattr(s.m,"lm_head") else s.m.embed_tokens.weight.data
        s.ix=torch.arange(1,T-1,4); s.H=[s.m.embed_tokens(X)]
        for k in range(s.N): s.H.append(s.H[-1]+s.g(k,s.H[-1]))
        s.f=s.fin(s.H[-1]); s.lp=[(s.f[i:i+128]@s.E.T).log_softmax(-1).half() for i in range(0,len(s.f),128)]
    def g(s,k,h):
        b=s.m.layers[k//2]; return b.self_attn(hidden_states=b.input_layernorm(h),attention_mask=None,position_embeddings=s.P)[0] if k%2==0 else b.mlp(b.post_attention_layernorm(h))
    def fin(s,h): return s.m.norm(h)[:,s.ix].reshape(-1,h.shape[-1])
    def klw(s,h):
        g=s.fin(h); o=[]
        for i,lp in zip(range(0,len(g),128),s.lp): lp=lp.float(); o.append((lp.exp()*(lp-(g[i:i+128]@s.E.T).log_softmax(-1))).sum(-1))
        return torch.cat(o).reshape(len(h),-1).mean(1).double().numpy()
    def tail(s,k,e):
        """KL a window when error e is added after group k, original network afterwards"""
        h=s.H[k+1]+e; h[:,0]=s.H[k+1][:,0]
        for j in range(k+1,s.N): h=h+s.g(j,h); h[:,0]=s.H[j+1][:,0]
        return s.klw(h)
    def mod(s,k,t): return s.m.layers[k//2].get_submodule(PATH[t])
