"""Explicit pre-norm block (Qwen3 / Llama form) and its forward-mode derivative. Original model only; error operators = hat - original at the original stream."""
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory")
from common import *
import common, carto_any as cy
from torch.func import jvp, vmap
from types import SimpleNamespace
MODELS={"q":("Qwen/Qwen3-0.6B-Base","da87bfb608c14b7cf20ba1ce41287e8de496c0cd"),"s":("HuggingFaceTB/SmolLM2-360M","f8027fd0eaeea54caa13c31d31b9fdc459c38b49"),
        "7":("Qwen/Qwen3-1.7B-Base","ea980cb0a6c2ae4b936e82123acc929f1cec04c1")}
SPL={"q":H/"untrained/b1.0","s":H/"untrained/smol1.0"}
def start(w):
    sid,rev=MODELS[w]; common.ID,common.REV=sid,rev; m=cy.load_model(sid,rev)
    for p in m.parameters(): p.requires_grad_(False)
    return m
def rms(x,w,eps): return x*w*(x.square().mean(-1,keepdim=True)+eps).rsqrt()
class Block:
    def __init__(s,b,cfg):
        g=lambda k:b.get_submodule(ch.PATHS[k]).weight.data; s.W={k:g(k) for k in ch.PATHS}
        assert b.self_attn.q_proj.bias is None and b.mlp.up_proj.bias is None
        s.n1,s.n2=b.input_layernorm.weight.data,b.post_attention_layernorm.weight.data; s.eps=cfg.rms_norm_eps
        s.qn=getattr(b.self_attn,"q_norm",None); s.kn=getattr(b.self_attn,"k_norm",None)
        s.qn=s.qn.weight.data if hasattr(s.qn,"weight") else None; s.kn=s.kn.weight.data if hasattr(s.kn,"weight") else None
        s.hq,s.hk=cfg.num_attention_heads,cfg.num_key_value_heads; s.hd=s.W["q"].shape[0]//s.hq
    def swap(s,U):
        import copy; t=copy.copy(s); t.W=dict(s.W); t.W.update(U); return t
    def attn(s,h,P):
        W=s.W; B,T,_=h.shape; x=rms(h,s.n1,s.eps); c,si=P[0][:,None],P[1][:,None]
        q=(x@W["q"].T).view(B,T,s.hq,s.hd); k=(x@W["k"].T).view(B,T,s.hk,s.hd); v=(x@W["v"].T).view(B,T,s.hk,s.hd).transpose(1,2)
        if s.qn is not None: q=rms(q,s.qn,s.eps); k=rms(k,s.kn,s.eps)
        q,k=q.transpose(1,2),k.transpose(1,2); d=s.hd//2
        rot=lambda t:t*c+torch.cat((-t[...,d:],t[...,:d]),-1)*si
        r=s.hq//s.hk; rep=lambda t:t[:,:,None].expand(B,s.hk,r,T,s.hd).reshape(B,s.hq,T,s.hd)
        a=(rot(q)@rep(rot(k)).transpose(-1,-2))*s.hd**-.5
        a=a.masked_fill(torch.ones(T,T,dtype=torch.bool).triu(1),float("-inf")).softmax(-1)
        return (a@rep(v)).transpose(1,2).reshape(B,T,-1)@W["o"].T
    def z(s,mid):
        u=rms(mid,s.n2,s.eps); g=u@s.W["gate"].T; return .5*g*(1+torch.tanh(g*.5))*(u@s.W["up"].T)
    def mlp(s,mid): return s.z(mid)@s.W["down"].T
def J(f,h,d,batch=False,cs=4):
    """derivative of f at h along d; batch: d has a leading axis of directions"""
    if not batch: return jvp(f,(h,),(d,))[1]
    return vmap(lambda x:jvp(f,(h,),(x,))[1],chunk_size=cs)(d)
def splices(m,w,d=None):
    d=d or SPL[w]; O=[Block(b,m.config) for b in m.layers]; A=[]
    for L,b in enumerate(O):
        U={}
        for g in ("mlp","attn"): U|=load_file(str(d/f"{L:02d}.{g}.coded.safetensors"))
        A.append(b.swap(U))
    return O,A
say=lambda *a:print(f"[{time.perf_counter()-_t0:6.0f}]",*a,flush=True); _t0=time.perf_counter()
