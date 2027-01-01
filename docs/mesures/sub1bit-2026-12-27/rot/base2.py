"""Bench of rot, part E: model from W (q 0.6B, s SmolLM2-360M). As base.py otherwise. Qwen3-0.6B-Base, the duel's validation windows, original and coded model. DEV from the environment (cpu here)."""
import os,sys; sys.dont_write_bytecode=True; os.environ.setdefault("DEV","cpu"); os.environ["HF_HUB_OFFLINE"]="1"
from pathlib import Path
S=Path(__file__).resolve().parent; sys.path[:0]=[str(S),"/Users/pjmalandrino/llvq-sub1bit-runs/theory5"]
from lib import *; from gq2 import MOD,rtng; from ids import ids_
torch.set_num_threads(int(os.environ.get("THREADS","4"))); w=os.environ.get("W","q"); common.ID,common.REV=MOD[w]; T=1024; NF,NS,NC=20,4,64; BS=8; NV=int(os.environ.get("NV","8"))
m=cy.load_model(*MOD[w]).to(DEV).eval(); [p.requires_grad_(False) for p in m.parameters()]; P=pe_(m,T); N=2*len(m.layers); NAMES=(("q","k","v","o"),("gate","up","down")); D=m.config.hidden_size
mod=lambda k,t:m.layers[k//2].get_submodule(ch.PATHS[t])
def raw1(k,h):
    B=m.layers[k//2]; return B.self_attn(hidden_states=B.input_layernorm(h),attention_mask=None,position_embeddings=P)[0] if k%2==0 else B.mlp(B.post_attention_layernorm(h))
def run(k,h): return torch.cat([raw1(k,h[i:i+BS]) for i in range(0,len(h),BS)])
class Coded:
    def __init__(s,k,kind):
        s.k=k; o={t:mod(k,t).weight.data for t in NAMES[k%2]}; s.o=o
        if k==0: s.c=o
        elif kind[0]=="r": s.c={t:rtng(W,int(kind[1])) for t,W in o.items()}
        else:
            x=load_file(str(R/(f"shuffle/w/q_{kind}" if w=="q" else f"threshold/w/s_{kind}")/f"{k//2:02d}.safetensors" if kind[0]=="g" else R/("theory7a/w/Q06" if w=="q" else "theory7b/resp/smlinks")/(f"{k//2:02d}.attn.product.safetensors" if k%2==0 else f"{k//2:02d}.mlp.neurons.safetensors"))); s.c={t:x[t].float().to(DEV) for t in o}
    def __call__(s,h):
        for t,v in s.c.items(): mod(s.k,t).weight.data=v
        try: return run(s.k,h)
        finally:
            for t,v in s.o.items(): mod(s.k,t).weight.data=v
def z0(x): x=x.clone(); x[:,0]=0; return x
def windows(split):
    g=sb.grid(ids_(w,split),2048)
    if split=="validation": return torch.stack([torch.from_numpy(np.asarray(x[:T]).copy()) for x in g[:NV]]).long().to(DEV)
    pm=np.random.default_rng(11).permutation(len(g)); return torch.stack([torch.from_numpy(np.asarray(g[j][:T]).copy()) for j in pm[8:8+NF+NS+NC]]).long().to(DEV)       # never the 8 windows the shuffle bench read, never validation
emb=lambda X:m.embed_tokens(X); flat=lambda x:x[:,1:].reshape(-1,x.shape[-1]); dbl=lambda x:x.cpu().double()
IX=torch.arange(1,T-1,4,device=DEV); EW=m.embed_tokens.weight.data
def fin(h): return m.norm(h)[:,IX].reshape(-1,D)
def logp(f): return [(f[i:i+256]@EW.T).log_softmax(-1) for i in range(0,len(f),256)]                                      # one chunk is one window
def kl(lp,h):
    f=fin(h); return np.array([float((p.exp()*(p-(f[i*256:(i+1)*256]@EW.T).log_softmax(-1))).sum(-1).double().mean()) for i,p in enumerate(lp)])
def expl(F_,g,G,q):                                                                                                       # v4's explained part at the stream seen: -Q g + b |h| - Q' G
    y=F_["mv"]+(g/q-F_["mu"])@F_["Z"].T
    return q*(y if F_["Zp"] is None else y+(G/q)@F_["Zp"].T)
