"""Clean KL bookkeeping, everything coded, on compose.py's six windows. At every block l, read through the ORIGINAL tail:
U_l  the unrepaired stream (E0 model); A_l the repaired stream before this block's repair (map's down); B_l after (seqd down).
usage: traj.py q|s"""
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory")
from common import *
import carto_any as cy
w=sys.argv[1]; T=1024
sid,rev,d,seq,n=(ID,REV,"b1.0","seqd_q",28) if w=="q" else ("HuggingFaceTB/SmolLM2-360M","f8027fd0eaeea54caa13c31d31b9fdc459c38b49","smol1.0","seqd_s",32)
import common; common.ID,common.REV=sid,rev
org=cy.load_model(sid,rev); m=cy.load_model(sid,rev); P=pe(m,T); X=torch.stack(wins(T,3,3)); V=org.embed_tokens.weight.T; t0=time.perf_counter()
D1={}
for L in range(n):
    for g in ("mlp","attn"):
        for t,x in load_file(str(H/f"untrained/{d}/{L:02d}.{g}.coded.safetensors")).items(): m.layers[L].get_submodule(ch.PATHS[t]).weight.data=x
    D1[L]=load_file(str(H/seq/f"{L:02d}.safetensors"))["down"]
f=lambda b,h:b(h,attention_mask=None,position_embeddings=P)
def tail(l,h):
    for b in org.layers[l:]: h=f(b,h)
    return org.norm(h)[:,1:-1:4]
y=org.embed_tokens(X); Fin=tail(0,y); La=(Fin@V).log_softmax(-1); Pa=La.exp()
kl=lambda h:(Pa*(La-(h@V).log_softmax(-1))).sum(-1).mean(1).numpy()
u=y.clone(); s=y.clone(); R=[]
def par(b,h):
    mid=h+b.self_attn(hidden_states=b.input_layernorm(h),attention_mask=None,position_embeddings=P)[0]; return mid,b.post_attention_layernorm(mid)
rel=lambda h:((h-y)[:,1:].square().sum(-1)/y[:,1:].square().sum(-1)).mean(1).numpy()
for L in range(n):
    y=f(org.layers[L],y); b=m.layers[L]; u=f(b,u).clone(); u[:,0]=y[:,0]
    mid,v=par(b,s); z=b.mlp.act_fn(b.mlp.gate_proj(v))*b.mlp.up_proj(v); a=mid+z@b.mlp.down_proj.weight.T; s=mid+z@D1[L].T; a[:,0]=y[:,0]; s[:,0]=y[:,0]
    r=np.stack([kl(tail(L+1,h)) for h in (u,a,s)]+[rel(h) for h in (u,a,s)]); R.append(r)
    print(f"[{time.perf_counter()-t0:5.0f}] {L} KL U {r[0].mean():.4f} A {r[1].mean():.4f} B {r[2].mean():.4f} | rel err U {r[3].mean():.4f} A {r[4].mean():.4f} B {r[5].mean():.4f}",flush=True)
    np.save(f"/Users/pjmalandrino/llvq-sub1bit-runs/theory2/traj_{w}.npy",np.array(R))
