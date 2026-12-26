"""One bench for two models. CPU, 4 threads. q = Qwen3-0.6B, p = Pleias-350m. Splices read only from theory7a/w. 8 validation windows of 1,024, positions 1::4, first position restored, block 0's attention ORIGINAL (index 0 never compressed)."""
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory5")
from an import *

O=R/"theory7b"/"resp"; MODELS["p"]=("PleIAs/Pleias-350m-Preview","f175e52d0411f2c5273b5de549ddc98ce7f3f5d6"); W7={"s":R/"theory7b/resp/smlinks","q":R/"theory7a/w/Q06","p":R/"theory7a/w/PLE"}; T=1024
class Bench:
    def __init__(s,w):
        s.w=w; s.org=start(w); s.m=start(w); s.n=len(s.org.layers); s.N=2*s.n; s.P=pe_(s.org,T); s.E=s.org.lm_head.weight.data if hasattr(s.org,"lm_head") else s.org.embed_tokens.weight.data
        X=torch.stack([x[:T] for x in val(w,8)]).to(DEV); s.ix=torch.arange(1,T-1,4,device=DEV); s.amp=np.ones(s.N); s.H=[s.org.embed_tokens(X)]; s.g=[]
        for k in range(s.N): o=s.raw(s.org,k,s.H[-1]); s.H.append(s.H[-1]+o)
        s.f=s.fin(s.H[-1]); s.lp=[(s.f[c]@s.E.T).log_softmax(-1).half() for c in chunks(len(s.f),128)]; s.e={}
    def raw(s,M,k,h):
        b=M.layers[k//2]; return b.self_attn(hidden_states=b.input_layernorm(h),attention_mask=None,position_embeddings=s.P)[0] if k%2==0 else b.mlp(b.post_attention_layernorm(h))
    def fin(s,h): return s.org.norm(h)[:,s.ix].reshape(-1,h.shape[-1])
    def kl(s,h):
        g=s.fin(h); r=0.
        for c,lp in zip(chunks(len(g),128),s.lp): lp=lp.float(); r+=float((lp.exp()*(lp-(g[c]@s.E.T).log_softmax(-1))).sum())
        return r/len(g)
    def load(s,ks,kind):
        """weights of kind into the groups ks (attention always the coded product)"""
        for k in ks:
            l=k//2; b=s.m.layers[l]; o=s.org.layers[l]
            if k%2==0: x=load_file(str(W7[s.w]/f"{l:02d}.attn.product.safetensors"))
            elif kind in("neurons","product","mirror"): kd="neurons" if kind=="mirror" else kind; x=load_file(str(W7[s.w]/f"{l:02d}.mlp.{kd}.safetensors"))
            elif kind in("rdelr","gausr"): x=load_file(str(O/f"w_{s.w}"/f"{l:02d}.{kind}.safetensors"))
            else:
                kn=.5 if kind=="gaus5" else .3; kind_=kind; kind="gaus" if kind=="gaus5" else kind
                g=torch.Generator().manual_seed(1000+l); x={t:o.get_submodule(ch.PATHS[t]).weight.data.cpu() for t in("up","gate","down")}
                if kind=="rdel": d=x["down"].clone(); d[:,torch.randperm(d.shape[1],generator=g)[:d.shape[1]//2]]=0; x["down"]=d
                if kind=="gaus": x={t:v+kn*v.norm()/(v.numel()**.5)*torch.randn(v.shape,generator=g) for t,v in x.items()}
                kind=kind_
            for t,v in x.items(): b.get_submodule(ch.PATHS[t]).weight.data=v.float().to(DEV)
        for k in ks: s.e[k]=s.raw(s.m,k,s.H[k])-s.raw(s.org,k,s.H[k])
    def comp(s,k,h,a=None):
        a=s.amp[k] if a is None else a; c=s.raw(s.m,k,h)
        if a==1: return c
        o=s.raw(s.org,k,h); return o+float(a)*(c-o)
    def single(s,k,a):
        h=s.H[k+1]+float(a)*s.e[k]; h[:,0]=s.H[k+1][:,0]
        for j in range(k+1,s.N): h=h+s.raw(s.org,j,h); h[:,0]=s.H[j+1][:,0]
        return s.kl(h)
    def joint(s,sel,eta=1):
        """groups of sel compressed; eta 1 the assembly, eta 0 the same sources carried by the original network"""
        h=s.H[0]
        for k in range(s.N):
            h=h+((s.comp(k,h) if eta else s.raw(s.org,k,h)+float(s.amp[k])*s.e[k]) if k in sel else s.raw(s.org,k,h)); h[:,0]=s.H[k+1][:,0]
        return s.kl(h)
def solve(f,target,a,tol=.01,it=8):
    """amplitude with f(a)=target; secant on logs with a bracket"""
    lo,hi=0.,None; pa=pk=None
    for _ in range(it):
        k=f(a)
        if abs(k/target-1)<tol: break
        lo,hi=(a,hi) if k<target else (lo,a); p=2. if pa is None or abs(np.log(a/pa))<.01 else float(np.clip(np.log(k/pk)/np.log(a/pa),1.2,4)); pa,pk=a,k; b=a*(target/k)**(1/p)
        a=b if (hi is None or b<hi) and b>lo else (lo+hi)/2
    return a,k
