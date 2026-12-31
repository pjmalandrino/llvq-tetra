"""CPU only (PRICE_DEV=cpu). WikiText-2 TRAIN windows only: the price windows and the build's calibration windows, by prices/common.py.
Weights read: the original, HAND's reconstruction, the isolated cells. Nothing is written outside this folder."""
import os, sys; os.environ["PRICE_DEV"]="cpu"; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/autoquant/sub1/prices")
from common import *
from safetensors.torch import load_file
assert DEV=="cpu"; OUTD=Path(__file__).parent; GR={"qk":"qk","vo":"vo","mlp":("gate","up","down")}
cal,pr,ids=windows(); org=load(); head=org.embed_tokens.weight; emb=org.embed_tokens; pe=org.rotary_emb(emb.weight[None,:1],torch.arange(T)[None])
pe1=org.rotary_emb(emb.weight[None,:1],torch.zeros(1,1,dtype=torch.long)); C=sk.constants(org,np.random.default_rng([SEED,2]).choice(ids,2048),pe1)
W0=[{t:b.get_submodule(p).weight.data for t,p in PATHS.items()} for b in org.layers]
def refs(X):
    "the original without any stored position, before the hooks exist"
    with torch.no_grad(): return finals_of(org,pe,emb(X),0,bs=1)
def install():
    for L,b in enumerate(org.layers):
        if L>=START-1: b.sink=sk.Store(C[L][0] if L>=START else None,C[L][1] if L>=START else None,C[L][2]); sk.install(b)
def codes_iso(): return [{k:x for f in ("attn","mlp") for k,x in load_file(str(P/f"cells/{f}_{L:02d}.safetensors")).items()} for L in range(NB)]
def codes_hand():
    out=[]
    for L in range(NB):
        d=load_file(str(HAND/f"recon/block_{L:02d}.safetensors")); w={t:d[f"layers.{L}.{p}.weight"] for t,p in PATHS.items()}
        extra=[k for k in d if not any(k==f"layers.{L}.{p}.weight" for p in PATHS.values())]
        own=dict(org.named_parameters())
        assert all(torch.equal(d[k],own[k]) for k in extra),extra
        f=HAND/f"sink/sink_{L:02d}.npz"
        if f.exists():
            z=np.load(f)
            if "v" in z: w["sink_v"]=torch.from_numpy(z["v"]); assert (torch.from_numpy(z["k"])-C[L][0]).abs().max()<1e-3*C[L][0].abs().max(),L
        out.append(w)
    return out
ORIG=[dict(W0[L])|({"sink_v":C[L][1]} if L>=START else {}) for L in range(NB)]
class Put:
    def __init__(s,b,w): s.b,s.w=b,w
    def __enter__(s):
        s.o={t:s.b.get_submodule(PATHS[t]).weight.data for t in s.w if t in PATHS}
        for t in s.o: s.b.get_submodule(PATHS[t]).weight.data=s.w[t]
        if s.w.get("sink_v") is not None: s.v=s.b.sink.v; s.b.sink.v=s.w["sink_v"]
    def __exit__(s,*_):
        for t,x in s.o.items(): s.b.get_submodule(PATHS[t]).weight.data=x
        if s.w.get("sink_v") is not None: s.b.sink.v=s.v
pick=lambda w,g:{t:w[t] for t in GR[g]}|({"sink_v":w["sink_v"]} if g=="vo" and "sink_v" in w else {})
att_=lambda w:pick(w,"qk")|pick(w,"vo")
att=lambda b,h:b.self_attn(hidden_states=b.input_layernorm(h),attention_mask=None,position_embeddings=pe)[0]
mlp=lambda b,h:b.mlp(b.post_attention_layernorm(h))
st=lambda b,x:sk.first(x,b.sink.h) if getattr(b,"sink",None) is not None else x
def kl1(f,ref): return gt.kl_grad(f[0][:-1],ref[:-1],head,False)[0]
@torch.no_grad()
def run(codes,h,L0=0,keep=None):
    "assembled model from block L0 on, one window; keep: list that receives the stream entering each block"
    for L in range(L0,NB):
        if keep is not None: keep.append(h)
        b=org.layers[L]
        with Put(b,codes[L]): h=b(h,attention_mask=None,position_embeddings=pe)
    return org.norm(h)
