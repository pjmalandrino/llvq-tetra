"""Shared readers of theory5. CPU by default; DEV=mps to use the GPU. Validation windows only."""
import os,sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory")
from common import *
import common, carto_any as cy, sink
DEV=os.environ.get("DEV","cpu")
MODELS={"q":(ID,REV),"s":("HuggingFaceTB/SmolLM2-360M","f8027fd0eaeea54caa13c31d31b9fdc459c38b49"),"b":("Qwen/Qwen3-1.7B-Base","ea980cb0a6c2ae4b936e82123acc929f1cec04c1"),
        "l":("unsloth/Llama-3.2-1B","9535bd9b1d1dea6acafbdc4813b728796aeb28da")}
SPL={"q":H/"untrained/b1.0","s":H/"untrained/smol1.0","b":R/"theory4b/untrained/b17"}
def start(w): common.ID,common.REV=MODELS[w]; return cy.load_model(*MODELS[w]).to(DEV).eval()
def val(w,n=20,T=2048): return [torch.from_numpy(x[:T]) for x in sb.grid(sb.split_ids(*MODELS[w],"validation",R/"cache"),2048)[:n]]
def unigram(w,V):
    ids=torch.from_numpy(sb.split_ids(*MODELS[w],"train",R/"cache")[:2_000_000].astype(np.int64)); u=torch.bincount(ids,minlength=V).float()+.1; return (u/u.sum()).log().to(DEV)
def states(m,X,O=None):
    """final normalised states, first position of every block restored to O if given; returns states and first positions"""
    F_,Q=[],[]
    for i,x in enumerate(X):
        P=pe_(m,len(x)); h=m.embed_tokens(x[None].to(DEV)); o=[]
        for l,b in enumerate(m.layers):
            h=b(h,attention_mask=None,position_embeddings=P)
            if O is not None: h=h.clone(); h[:,0]=O[i][l]
            o.append(h[0,0].clone())
        F_.append(m.norm(h)[0,:-1]); Q.append(o)
    return torch.stack(F_),Q
def pe_(m,T): return m.rotary_emb(torch.zeros(1,1,m.config.hidden_size,device=DEV),torch.arange(T,device=DEV)[None])
def put(m,files):
    for p in files:
        for t,x in load_file(str(p)).items(): m.layers[int(p.name[:2])].get_submodule(ch.PATHS[t]).weight.data=x.to(DEV)
say=lambda *a:print(f"[{time.perf_counter()-_t:5.0f}]",*a,flush=True); _t=time.perf_counter()
