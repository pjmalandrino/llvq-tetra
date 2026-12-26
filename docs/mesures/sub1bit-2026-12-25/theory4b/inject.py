"""Where does joint > sum come from? Coded untrained splices of theory/ (1.0 b/w), six windows of 1,024. usage: inject.py q|s [scale]
f_k = compressed group minus original group, both read on the ORIGINAL stream (needs no assembled model).
S: singles. FROZEN: all f_k injected as constants in the original network. TRUE: the compressed model.
Exact energy ledger along each joint path, per token divided by |h|^2: e' = T + F, T = e + b(h+e) - b(h) (original block), F = bhat(h+e) - b(h+e).
R' = |T|^2 + |F|^2 + 2<T,F>. Kept: |T|^2/|e|^2 dilution included (gain), |F|^2, |f|^2, cosine(T,F)."""
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory")
from common import *
import common, carto_any as cy
w=sys.argv[1]; T=1024
sid,rev,d,n=(ID,REV,"b1.0",28) if w=="q" else ("Qwen/Qwen3-1.7B-Base","ea980cb0a6c2ae4b936e82123acc929f1cec04c1","b17",28) if w=="b" else ("HuggingFaceTB/SmolLM2-360M","f8027fd0eaeea54caa13c31d31b9fdc459c38b49","smol1.0",32)
common.ID,common.REV=sid,rev; org=cy.load_model(sid,rev); m=cy.load_model(sid,rev); P=pe(m,T); X=torch.stack(wins(T,3,3)); V=org.embed_tokens.weight.T; t0=time.perf_counter()
for L in range(n):
    for g in ("mlp","attn"):
        for t,x in load_file(str((H if w!="b" else R/"theory4b")/f"untrained/{d}/{L:02d}.{g}.coded.safetensors")).items(): m.layers[L].get_submodule(ch.PATHS[t]).weight.data=x
def out(M,k,h):
    b=M.layers[k//2]
    return b.self_attn(hidden_states=b.input_layernorm(h),attention_mask=None,position_embeddings=P)[0] if k%2==0 else b.mlp(b.post_attention_layernorm(h))
N=2*n; H0=[org.embed_tokens(X)]; f=[]
for k in range(N):
    o=out(org,k,H0[-1]); e=out(m,k,H0[-1])-o; e[:,0]=0; f.append(e.half()); H0.append(H0[-1]+o)
La=(org.norm(H0[-1])[:,1:-1:4]@V).log_softmax(-1); Pa=La.exp(); kl=lambda h:float((Pa*(La-(org.norm(h)[:,1:-1:4]@V).log_softmax(-1))).sum(-1).mean())
sq=lambda x:x.square().sum(-1); res={}
say=lambda *a:print(f"[{time.perf_counter()-t0:5.0f}]",*a,flush=True); say("setup")
q=[1/sq(h)[:,1:] for h in H0]; ip=lambda a,b,k:float(((a*b).sum(-1)[:,1:]*q[k]).mean())
C=np.zeros((N,N))
fl=[(f[k].float()[:,1:]*q[k+1].sqrt()[...,None]) for k in range(N)]
for a in range(N):
    for b in range(a+1): C[a,b]=C[b,a]=float((fl[a]*fl[b]).sum(-1).mean())
res["C"]=C; del fl; say("gram of the fresh errors in the stream done")
KIND={"all":lambda k:True,"mlp":lambda k:k%2==1,"attn":lambda k:k%2==0}
for name,sel in KIND.items():
    for mode in ("true","frozen"):
        e=torch.zeros_like(H0[0]); led=[]
        for k in range(N):
            h=H0[k]+e; o=out(org,k,h); Tt=h+o-H0[k+1]; Tt[:,0]=0
            F_=torch.zeros_like(e) if not sel(k) else ((out(m,k,h)-o) if mode=="true" else f[k].float()); F_[:,0]=0
            r0=ip(e,e,k); tt=ip(Tt,Tt,k+1); ff=ip(F_,F_,k+1); tf=ip(Tt,F_,k+1); e=Tt+F_; led.append((r0,tt,ff,tf,C[k,k] if sel(k) else 0,ip(F_,f[k].float(),k+1),kl(H0[N]+e) if k==N-1 else np.nan))
        res[f"{name}_{mode}"]=np.array(led); say(name,mode,"KL",round(led[-1][-1],4),"final rel err",round(led[-1][1]+led[-1][2]+2*led[-1][3],4))
    np.savez(f"inject_{w}.npz",**res)
K1=np.zeros(N); R1=np.zeros((N,N))
for k in range(N):
    h=H0[k+1]+f[k].float(); R1[k,k]=C[k,k]
    for j in range(k+1,N): h=h+out(org,j,h); h[:,0]=H0[j+1][:,0]; R1[k,j]=ip(h-H0[j+1],h-H0[j+1],j+1)
    K1[k]=kl(h)
res["K1"]=K1; res["R1"]=R1; np.savez(f"inject_{w}.npz",**res)
say("S",K1.sum().round(4),"mlp",K1[1::2].sum().round(4),"attn",K1[::2].sum().round(4),"sum of final rel err",R1[:,-1].sum().round(4),"mlp",R1[1::2,-1].sum().round(4),"attn",R1[::2,-1].sum().round(4))
