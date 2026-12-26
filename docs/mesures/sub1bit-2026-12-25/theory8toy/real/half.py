# lines 4 and 5 of PREDICT-real.md on Qwen3-0.6B: moved errors, per-position singles, the joint, 8 random halves. theory6's protocol
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory5")
from an import *
w="q"; T=1024; X=[x[:T] for x in val(w,4)]; org=start(w); m=start(w); put(m,sorted(SPL[w].glob("*.coded.safetensors"))); N=2*len(org.layers); P=pe_(org,T); XX=torch.stack(X); g0=torch.Generator().manual_seed(1)
E=org.embed_tokens.weight.data; IX=torch.arange(1,T-1,4); D=E.shape[1]
def out(M,k,h):
    b=M.layers[k//2]; return b.self_attn(hidden_states=b.input_layernorm(h),attention_mask=None,position_embeddings=P)[0] if k%2==0 else b.mlp(b.post_attention_layernorm(h))
H0=[org.embed_tokens(XX)]; e=[]
for k in range(N): o=out(org,k,H0[-1]); d=out(m,k,H0[-1])-o; d[:,0]=0; e.append(d); H0.append(H0[-1]+o)
def noise(d): r=int(torch.randint(100,T-100,(1,),generator=g0)); s=(torch.randint(0,2,(4,T-1,1),generator=g0)*2-1).float(); z=torch.zeros_like(d); z[:,1:]=torch.roll(d[:,1:],r,1)*s; return z
fin=lambda h:org.norm(h)[:,IX].reshape(-1,D); f=fin(H0[N]); LP=[(f[s]@E.T).log_softmax(-1) for s in chunks(len(f),128)]
pm=torch.cat([l.max(1)[0].exp() for l in LP]).numpy(); en=torch.cat([-(l.exp()*l).sum(1) for l in LP]).numpy()
def kl(h): g=fin(h); return torch.cat([(l.exp()*(l-(g[s]@E.T).log_softmax(-1))).sum(1) for s,l in zip(chunks(len(f),128),LP)]).numpy()
S=[]
for k in range(N):
    h=H0[k+1]+noise(e[k])
    for j in range(k+1,N): h=h+out(org,j,h); h[:,0]=H0[j+1][:,0]
    S.append(kl(h))
S=np.stack(S); say("singles",S.mean(1).sum())
def joint(sel):
    h=H0[0]
    for k in range(N):
        o=out(org,k,h)
        if k in sel: o=o+noise(e[k])*(h.norm(dim=-1,keepdim=True)/H0[k].norm(dim=-1,keepdim=True))
        h=h+o; h[:,0]=H0[k+1][:,0]
    return kl(h)
J=np.mean([joint(set(range(N))) for _ in range(4)],0); say("all: factor %.3f"%(J.mean()/S.mean(1).sum())); s=S.sum(0)
for nm,q in (("pmax>.9",pm>.9),("entropy>3",en>3),("rest",(pm<=.9)&(en<=3))): say(nm,"positions",int(q.sum()),"singles %.3f joint %.3f factor %.2f"%(s[q].mean(),J[q].mean(),J[q].mean()/s[q].mean()))
F_=[]; rg=np.random.default_rng(0)
for _ in range(8): c=set(rg.permutation(N)[:N//2].tolist()); F_.append(joint(c).mean()/S[sorted(c)].mean(1).sum())
say("halves",np.round(F_,2).tolist(),"mean %.3f sd %.3f"%(np.mean(F_),np.std(F_,ddof=1))); np.savez(Path(__file__).parent/"half_q.npz",S=S,J=J,pm=pm,en=en)
