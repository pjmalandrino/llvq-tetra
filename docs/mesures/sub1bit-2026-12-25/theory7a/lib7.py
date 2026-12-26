import os,sys
for v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS"): os.environ[v]="4"
os.environ["HF_HUB_OFFLINE"]="1"; sys.dont_write_bytecode=True
W="/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit"; sys.path.insert(0,W)
from pathlib import Path
import carto as ca, carto_any as cy, numpy as np, torch, time
from safetensors.torch import load_file
sb=ca.sb; ch=ca.ch; torch.set_num_threads(4); torch.set_grad_enabled(False)
R=Path.home()/"llvq-sub1bit-runs"; H=R/"theory7a"; DEV=os.environ.get("DEV","mps")
M={"Q06":("Qwen/Qwen3-0.6B-Base","da87bfb608c14b7cf20ba1ce41287e8de496c0cd"),"PLE":("PleIAs/Pleias-350m-Preview","f175e52d0411f2c5273b5de549ddc98ce7f3f5d6")}
t0=time.perf_counter(); say=lambda *a:print(f"[{time.perf_counter()-t0:5.0f}]",*a,flush=True)
class Net:
    """original weights + per-group errors; run(coef) = dict of (L,g)->amplitude, 0 where absent"""
    def __init__(s,w,cont,nw=8,T=1024,stride=2,split="validation"):
        s.w=w; s.m=cy.load_model(*M[w]).to(DEV).eval(); s.n=len(s.m.layers); s.T=T
        ids=sb.grid(sb.split_ids(*M[w],split,R/"cache"),2048)
        s.X=torch.stack([torch.from_numpy(np.asarray(x[:T])) for x in ids[:nw]]).to(DEV).long()
        s.pe=s.m.rotary_emb(torch.zeros(1,1,s.m.config.hidden_size,device=DEV),torch.arange(T,device=DEV)[None])
        s.W0={}; s.C={}
        for L in range(s.n):
            for g in("attn","mlp"):
                f=load_file(str(H/"w"/w/(f"{L:02d}.{g}.{'product' if g=='attn' else cont}.safetensors" if g=='attn' or cont in('neurons','product') else f"{cont}/{L:02d}.mlp.safetensors")))
                for t,x in f.items():
                    p=s.m.layers[L].get_submodule(ch.PATHS[t]); s.W0[L,g,t]=p.weight.data; s.C[L,g,t]=x.to(DEV)
        s.G=[(L,g) for L in range(s.n) for g in("attn","mlp")]
        s.E=s.m.embed_tokens.weight; s.ix=torch.arange(1,T-1,stride,device=DEV)
        s.st=[s.m.embed_tokens(s.X)]; s.first=[]
        h=s.st[0]
        for b in s.m.layers: h=b(h,attention_mask=None,position_embeddings=s.pe); s.first.append(h[:,0].clone()); s.st.append(h)
        s.f=s.fin(h); s.y=s.X[:,s.ix+1].reshape(-1)
    def fin(s,h): return s.m.norm(h)[:,s.ix].reshape(-1,h.shape[-1])
    def out(s,k,h,comp):
        """output of group k on stream h, original or compressed"""
        L,g=k; b=s.m.layers[L]
        for t in ("qkvo" if g=="attn" else ("gate","up","down")): b.get_submodule(ch.PATHS[t]).weight.data=s.C[L,g,t] if comp else s.W0[L,g,t]
        return b.self_attn(hidden_states=b.input_layernorm(h),attention_mask=None,position_embeddings=s.pe)[0] if g=="attn" else b.mlp(b.post_attention_layernorm(h))
    def run(s,c,restore=True,stream=False):
        """c: {group: eps}; group writes g + eps (g_hat - g) on the current stream"""
        lo=min([k[0] for k,v in c.items() if v],default=0); h=s.st[lo]; H_=[]
        for L in range(lo,s.n):
            for g in ("attn","mlp"):
                v=float(c.get((L,g),0.)); o=s.out((L,g),h,v==1.)
                if v not in (0.,1.): o=o+v*(s.out((L,g),h,True)-o)
                h=h+o
            if restore: h[:,0]=s.first[L]
            if stream: H_.append(h)
        return (s.fin(h),H_) if stream else s.fin(h)
    def kl(s,g,ch_=1024):
        """[KL(p||q), CE excess, KL(q||p), mean -ln BC, -ln mean BC, 1 - mean BC, mean arccos BC]"""
        k=torch.zeros(6,device=DEV)
        for i in range(0,len(g),ch_):
            a=(s.f[i:i+ch_]@s.E.T).log_softmax(-1); b=(g[i:i+ch_]@s.E.T).log_softmax(-1); d=a-b
            bc=((a+b)/2).exp().sum(-1).clamp(max=1.)
            k+=torch.stack([(a.exp()*d).sum(),d.gather(1,s.y[i:i+ch_,None]).sum(),-(b.exp()*d).sum(),-bc.log().sum(),bc.sum(),bc.arccos().sum()])
        r=(k/len(g)).tolist(); return r[0],r[1],r[2],r[3],-float(np.log(r[4])),1-r[4],r[5]
    def KL(s,c): return s.kl(s.run(c))
