"""E_cut(k) of the neuron cut with least-squares refit, for every block, from second moments of the original model (no KL, no splice).
usage: spectrum.py <model> <rev> <out>"""
from common import *
sid,rev,out=sys.argv[1:4]; m=ch.load_model(sid,rev); cfg=m.config; T=2048
cal=sb.grid(sb.split_ids(sid,rev,"train",R/"cache"),T); X=cal[np.random.default_rng(0).permutation(len(cal))[:10]]
P=m.rotary_emb(torch.zeros(1,1,cfg.hidden_size),torch.arange(T)[None]); hs=[m.embed_tokens(torch.from_numpy(w)[None]) for w in X]; res={}; t0=time.perf_counter()
N=cfg.intermediate_size; ks=sorted({int(N*f) for f in (.1,.15,.2,.2266,.25,.3,.3672,.4,.45,.4844,.55,.6,.66,.7422,.8,.86,.92,.97)})
for L,b in enumerate(m.layers):
    C=0; Hz=0; Ho=0; nx=[]; att=b.self_attn; zo=[]
    hk=att.o_proj.register_forward_pre_hook(lambda _m,a:zo.append(a[0][0]))
    e2=0
    for h in hs:
        x=b.input_layernorm(h); a=att(hidden_states=x,attention_mask=None,position_embeddings=P)[0]; mid=h+a; u=b.post_attention_layernorm(mid)[0]
        z=b.mlp.act_fn(b.mlp.gate_proj(u))*b.mlp.up_proj(u); y=b.mlp.down_proj(z); s=y.square().sum(-1,keepdim=True).rsqrt()   # E of the map: over the group's own output
        zz=(z*s)[1:]; C=C+zz.T@zz/len(zz); nx.append(mid+y[None])
        q=(1/(mid[0].norm(dim=-1,keepdim=True))); Hz=Hz+(x[0]*q)[1:].T@(x[0]*q)[1:]; oo=(zo.pop()*q)[1:]; Ho=Ho+oo.T@oo
    hk.remove(); hs=nx
    C=C.double()/len(hs); D=b.mlp.down_proj.weight.double(); G=D.T@D
    e=(C.diagonal()*G.diagonal()); o=torch.argsort(-e); Cs=C[o][:,o]; Gs=G[o][:,o]; tot=float((Cs*Gs).sum()); Cs=Cs+torch.eye(N)*1e-3*float(C.diagonal().mean())
    E=[]
    for k in ks:
        K=torch.linalg.solve(Cs[:k,:k],Cs[:k,k:]); Sc=Cs[k:,k:]-Cs[k:,:k]@K; E.append(float((Sc*Gs[k:,k:]).sum())/tot)
    e=e[o].numpy(); res[f"E{L}"]=np.array(E); res[f"T{L}"]=np.array([e[k:].sum()/e.sum() for k in ks]); res[f"e{L}"]=e
    lz=torch.linalg.cholesky(Hz.double()+1e-3*Hz.diagonal().mean().double()*torch.eye(len(Hz))); lo=torch.linalg.cholesky(Ho.double()+1e-3*Ho.diagonal().mean().double()*torch.eye(len(Ho)))
    for t,l in (("q",lz),("k",lz),("v",lz),("o",lo)): res[f"sv_{t}{L}"]=torch.linalg.svdvals(getattr(att,t+"_proj").weight.double()@l).square().numpy()
    print(L,f"{time.perf_counter()-t0:.0f}s"," ".join(f"{k}:{x:.3f}" for k,x in zip(ks,E)),flush=True)
np.savez(H/out,ks=np.array(ks),**res)
