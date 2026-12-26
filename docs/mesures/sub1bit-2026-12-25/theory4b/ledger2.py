"""Exact split of the joint path: e' = U + f, U = e + bhat(h+e) - bhat(h) (inherited error through the COMPRESSED block), f = bhat(h) - b(h) (fresh, on the
original stream, no assembly needed). R' = ghat R + D + 2 cos(U,f) sqrt(ghat R D). Also the gain the ORIGINAL block would give the same e. usage: ledger2.py q|s|b [t]"""
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory")
from common import *
import common, carto_any as cy
w=sys.argv[1]; T=1024
sid,rev,d,n={"q":(ID,REV,H/"untrained/b1.0",28),"s":("HuggingFaceTB/SmolLM2-360M","f8027fd0eaeea54caa13c31d31b9fdc459c38b49",H/"untrained/smol1.0",32),"b":("Qwen/Qwen3-1.7B-Base","ea980cb0a6c2ae4b936e82123acc929f1cec04c1",R/"theory4b/untrained/b17",28)}[w]
common.ID,common.REV=sid,rev; org=cy.load_model(sid,rev); m=cy.load_model(sid,rev); P=pe(m,T); X=torch.stack([wins(T,3,3)[i] for i in (0,1,3,4)])
for L in range(n):
    for g in ("mlp","attn"):
        for t,x in load_file(str(d/f"{L:02d}.{g}.coded.safetensors")).items(): m.layers[L].get_submodule(ch.PATHS[t]).weight.data=x
def out(M,k,h):
    b=M.layers[k//2]
    return b.self_attn(hidden_states=b.input_layernorm(h),attention_mask=None,position_embeddings=P)[0] if k%2==0 else b.mlp(b.post_attention_layernorm(h))
N=2*n; V=org.embed_tokens.weight.T; h0=[org.embed_tokens(X)]
for k in range(N): h0.append(h0[-1]+out(org,k,h0[-1]))
La=(org.norm(h0[N])[:,1:-1:4]@V).log_softmax(-1); Pa=La.exp(); kl=lambda h:float((Pa*(La-(org.norm(h)[:,1:-1:4]@V).log_softmax(-1))).sum(-1).mean()); res={}
for nm,sel in (("all",lambda k:1),("mlp",lambda k:k%2),("attn",lambda k:k%2==0)):
    e=torch.zeros_like(h0[0]); led=[]
    for k in range(N):
        q=1/h0[k+1].square().sum(-1)[:,1:]; ip=lambda a,b,q=q:float(((a*b).sum(-1)[:,1:]*q).mean()); M=m if sel(k) else org
        r=ip(e,e,1/h0[k].square().sum(-1)[:,1:]); o=out(org,k,h0[k]); c=out(m,k,h0[k]) if sel(k) else o; U=e+out(M,k,h0[k]+e)-c; G=e+out(org,k,h0[k]+e)-o; f=c-o; U[:,0]=0; f[:,0]=0; G[:,0]=0
        d1=ip(e,e); led.append((r,d1,ip(U,U),ip(f,f),ip(U,f),ip(G,G),ip(G,f),ip(e,f))); e=U+f
    a=np.array(led); res[nm]=a; Rf=a[-1,2]+a[-1,3]+2*a[-1,4]; K=kl(h0[N]+e); res[nm+"KL"]=K; res[nm+"R"]=Rf
    # sources transported by compressed gains, no cross term, against by original gains on the same path
    g1=np.where(a[:,0]>0,a[:,2]/np.maximum(a[:,0],1e-12),1); g0=np.where(a[:,0]>0,a[:,5]/np.maximum(a[:,0],1e-12),1); tr=lambda g:sum(a[k,3]*np.prod(g[k+1:]) for k in range(N))
    print(w,nm,f"KL {K:.3f} R {Rf:.4f} | sum D {a[:,3].sum():.3f} | transported by compressed gains, no cross {tr(g1):.4f} | by original gains {tr(g0):.4f} | mean cos(U,f) {np.mean(a[1:,4]/np.sqrt(np.maximum(a[1:,2]*a[1:,3],1e-20))[:]) :.4f} mean cos(G,f) {np.mean(a[1:,6]/np.sqrt(np.maximum(a[1:,5]*a[1:,3],1e-20))):.4f}",flush=True)
np.savez(f"ledger2_{w}.npz",**res)
