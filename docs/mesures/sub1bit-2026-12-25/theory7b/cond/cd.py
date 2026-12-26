"""dose of the closed form for the coded neurons, compressed stream, float down, excess loss. usage: cd.py q|p dose ..."""
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory7b/ortho")
from olib import *
w=sys.argv[1]; org=start(w); n=len(org.layers); T2=2048; Pe=pe_(org,T2); E=org.lm_head.weight.data if hasattr(org,"lm_head") else org.embed_tokens.weight.data
cal=sb.grid(sb.split_ids(*MODELS[w],"train",R/"cache"),T2); X=torch.stack([torch.from_numpy(x.copy()) for x in cal[np.random.default_rng(11).permutation(len(cal))[:24]]]).long().to(DEV); V=torch.stack(list(val(w,20))).long().to(DEV)
at=lambda M,l,h:h+M.layers[l].self_attn(hidden_states=M.layers[l].input_layernorm(h),attention_mask=None,position_embeddings=Pe)[0]
def nl(m,O=None):
    tot=0.; Q=[]
    for i,x in enumerate(V):
        h=m.embed_tokens(x[None]); q=[]
        for l in range(n):
            mid=at(m,l,h); h=mid+m.layers[l].mlp(m.layers[l].post_attention_layernorm(mid))
            if O is not None: h[:,0]=O[i][l]
            q.append(h[0,0].clone())
        f=m.norm(h)[0]; tot-=sum(float((f[c]@E.T).log_softmax(-1).gather(1,x[1:][c][:,None]).sum()) for c in chunks(T2-1,256)); Q.append(q)
    return tot/(20*(T2-1)),Q
L0,Q0=nl(org); say(w,"original ppl",np.exp(L0))
for d in map(float,sys.argv[2:]):
    m=start(w); S=[m.embed_tokens(x[None]) for x in X]; H=[s.clone() for s in S]
    for l in range(n):
        b=m.layers[l]; a=load_file(str(W7[w]/f"{l:02d}.attn.product.safetensors"))|load_file(str(W7[w]/f"{l:02d}.mlp.neurons.safetensors"))
        for t,v in a.items(): b.get_submodule(ch.PATHS[t]).weight.data=v.float().to(DEV)
        A=B=0.; mids=[]; H2=[]; Dn=b.mlp.down_proj.weight.data
        for s,h in zip(S,H):
            hm=at(org,l,h); y=hm+org.layers[l].mlp(org.layers[l].post_attention_layernorm(hm)); mid=at(m,l,s); u=b.post_attention_layernorm(mid)[0]; z=b.mlp.act_fn(b.mlp.gate_proj(u))*b.mlp.up_proj(u); q=y[0].norm(dim=-1,keepdim=True).reciprocal(); zq=(z*q)[1:]; r=((y-mid)[0]-z@Dn.T)[1:]*q[1:]; A=A+zq.T@zq; B=B+r.T@zq; mids.append((mid,u)); H2.append(y)
        A,B=A.cpu().double(),B.cpu().double(); I=torch.where(Dn.abs().sum(0).cpu()>0)[0]; A,B=A[I][:,I],B[:,I]; D=torch.zeros(Dn.shape); D[:,I]=torch.linalg.solve(A+.1*A.diagonal().mean()*torch.eye(len(I),dtype=torch.float64),B.T).T.float(); b.mlp.down_proj.weight.data=Dn+d*D.to(DEV)
        S=[mid+b.mlp(u)[None] for mid,u in mids]
        for s,y in zip(S,H2): s[:,0]=y[:,0]
        H=H2
    L,_=nl(m,Q0); say(w,"dose",d,"excess",round(L-L0,4),"ppl",round(float(np.exp(L)),3)); del m
