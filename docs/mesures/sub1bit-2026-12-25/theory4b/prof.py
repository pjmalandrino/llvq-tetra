"""Profiles of the ORIGINAL model only. Inject a small relative error after each group (attention or MLP) at every depth; read the relative error at every
later site and the final KL. Error kinds: iso (Gaussian, isotropic), nat (block output of another token minus this one's: lives where the group writes).
Site index 2l = after attention of block l, 2l+1 = after its MLP. usage: prof.py q|s|b [nwin] [D]"""
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory")
from common import *
import common, carto_any as cy
w=sys.argv[1]; nv=int(sys.argv[2]) if len(sys.argv)>2 else 4; D=float(sys.argv[3]) if len(sys.argv)>3 else .01; T=512
sid,rev={"q":(ID,REV),"s":("HuggingFaceTB/SmolLM2-360M","f8027fd0eaeea54caa13c31d31b9fdc459c38b49"),"b":("Qwen/Qwen3-1.7B-Base","ea980cb0a6c2ae4b936e82123acc929f1cec04c1")}[w]
common.ID,common.REV=sid,rev; m=cy.load_model(sid,rev); n=len(m.layers); P=pe(m,T); X=torch.stack(wins(T,nv//2,nv-nv//2)); V=m.embed_tokens.weight.T; t0=time.perf_counter()
att=lambda b,h:h+b.self_attn(hidden_states=b.input_layernorm(h),attention_mask=None,position_embeddings=P)[0]
def step(k,h): b=m.layers[k//2]; return att(b,h) if k%2==0 else h+b.mlp(b.post_attention_layernorm(h))
H0=[m.embed_tokens(X)]
for k in range(2*n): H0.append(step(k,H0[-1]))     # H0[k+1] = stream after site k
fin=m.norm(H0[-1])[:,1:-1:2]; La=(fin@V).log_softmax(-1); Pa=La.exp(); kl=lambda h:float((Pa*(La-(m.norm(h)[:,1:-1:2]@V).log_softmax(-1))).sum(-1).mean())
sq=lambda x:x.square().sum(-1); share=np.array([float(sq(H0[k+1]-H0[k])[:,1:].sum()/sq(H0[k+1])[:,1:].sum()) for k in range(2*n)]); sharet=np.array([float((sq(H0[k+1]-H0[k])/sq(H0[k+1]))[:,1:].mean()) for k in range(2*n)])
nrm=np.array([float(sq(h)[:,1:].mean()) for h in H0]); cosb=np.array([float((((H0[k+1]-H0[k])*H0[k]).sum(-1))[:,1:].sum()/(sq(H0[k+1]-H0[k])[:,1:].sum()*sq(H0[k])[:,1:].sum()).sqrt()) for k in range(2*n)])
rel=lambda h,k:float((sq(h-H0[k+1])/sq(H0[k+1]))[:,1:].mean())
g=torch.Generator().manual_seed(0); R=np.full((2,2*n,2*n),np.nan); K=np.zeros((2,2*n)); print("load",time.perf_counter()-t0,flush=True)
for k in range(2*n):
    h=H0[k+1]
    for j in range(2):
        if j==0: e=torch.randn(h.shape,generator=g)
        else: u=(h-H0[k]).reshape(-1,h.shape[-1]); e=(u[torch.randperm(len(u),generator=g)]-u).reshape(h.shape)
        e=e*(D*sq(h)/sq(e).clamp_min(1e-12)).sqrt()[...,None]; e[:,0]=0; x=h+e; R[j,k,k]=rel(x,k)
        for q in range(k+1,2*n): x=step(q,x); x[:,0]=H0[q+1][:,0]; R[j,k,q]=rel(x,q)
        K[j,k]=kl(x)
    print(f"[{time.perf_counter()-t0:5.0f}] {k//2}{'am'[k%2]} share {share[k]:.3f} | KL/D iso {K[0,k]/D:.2f} nat {K[1,k]/D:.2f} | final rel err over D iso {R[0,k,-1]/D:.2f} nat {R[1,k,-1]/D:.2f}",flush=True)
    np.savez(f"prof_{w}{'' if D==.01 else D}.npz",R=R,K=K,D=D,share=share,sharet=sharet,nrm=nrm,cosb=cosb)
