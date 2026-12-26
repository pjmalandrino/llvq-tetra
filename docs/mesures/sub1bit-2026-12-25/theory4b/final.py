"""Final normalised states of every single splice and of the joints, at output amplitude t = 1/4 and 1 (b + t (bhat - b)), saved at sampled positions.
usage: final.py q|s"""
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory")
from common import *
import common, carto_any as cy
w=sys.argv[1]; T=1024
sid,rev,d,n=(ID,REV,"b1.0",28) if w=="q" else ("Qwen/Qwen3-1.7B-Base","ea980cb0a6c2ae4b936e82123acc929f1cec04c1","b17",28) if w=="b" else ("HuggingFaceTB/SmolLM2-360M","f8027fd0eaeea54caa13c31d31b9fdc459c38b49","smol1.0",32)
common.ID,common.REV=sid,rev; org=cy.load_model(sid,rev); m=cy.load_model(sid,rev); P=pe(m,T); X=torch.stack([wins(T,3,3)[i] for i in (0,1,3,4)]); t0=time.perf_counter()
for L in range(n):
    for g in ("mlp","attn"):
        for t,x in load_file(str((H if w!="b" else R/"theory4b")/f"untrained/{d}/{L:02d}.{g}.coded.safetensors")).items(): m.layers[L].get_submodule(ch.PATHS[t]).weight.data=x
def out(M,k,h):
    b=M.layers[k//2]
    return b.self_attn(hidden_states=b.input_layernorm(h),attention_mask=None,position_embeddings=P)[0] if k%2==0 else b.mlp(b.post_attention_layernorm(h))
N=2*n; H0=[org.embed_tokens(X)]; f=[]
for k in range(N):
    o=out(org,k,H0[-1]); e=out(m,k,H0[-1])-o; e[:,0]=0; f.append(e.half()); H0.append(H0[-1]+o)
POS=slice(5,T-1,8); fin=lambda h:org.norm(h)[:,POS].reshape(-1,h.shape[-1])
F0=fin(H0[N]); S={"f0":F0,"h0":H0[N][:,POS].reshape(-1,F0.shape[1]).clone(),"tok":X[:,POS].reshape(-1),"nxt":X[:,6:T:8].reshape(-1)}; say=lambda *a:print(f"[{time.perf_counter()-t0:5.0f}]",*a,flush=True)
for t in (.25,1.):
    D=[]
    for k in range(N):
        h=H0[k+1]+t*f[k].float()
        for j in range(k+1,N): h=h+out(org,j,h); h[:,0]=H0[j+1][:,0]
        D.append((fin(h)-F0).half())
    S[f"D{t}"]=torch.stack(D); say("singles",t)
    for nm,sel in (("all",lambda k:1),("mlp",lambda k:k%2),("attn",lambda k:k%2==0)):
        for mode in ("true","frozen"):
            h=H0[0]
            for k in range(N):
                o=out(org,k,h); a=0 if not sel(k) else (t*(out(m,k,h)-o) if mode=="true" else t*f[k].float()); h=h+o+a; h[:,0]=H0[k+1][:,0]
            S[f"J{t}{nm}{mode}"]=(fin(h)-F0).half(); 
            if t==1: S[f"H{nm}{mode}"]=h[:,POS].reshape(-1,F0.shape[1]).half().clone()
    torch.save(S,f"final_{w}.pt"); say("joints",t)
