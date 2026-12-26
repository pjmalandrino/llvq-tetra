"""our containers after the closed form: scale of the coded `down`, group or row, fitted on the COMPRESSED stream block after block, after the coder. Excess loss on the 20 validation windows of 2,048. usage: c2.py q|p"""
from olib import *
w=sys.argv[1]; org=start(w); n=len(org.layers); T2=2048; Pe=pe_(org,T2); E=org.lm_head.weight.data if hasattr(org,"lm_head") else org.embed_tokens.weight.data
cal=sb.grid(sb.split_ids(*MODELS[w],"train",R/"cache"),T2); X=torch.stack([torch.from_numpy(x.copy()) for x in cal[np.random.default_rng(11).permutation(len(cal))[:16]]]).long().to(DEV); V=torch.stack([x for x in val(w,20)]).long().to(DEV)
at=lambda M,l,h:h+M.layers[l].self_attn(hidden_states=M.layers[l].input_layernorm(h),attention_mask=None,position_embeddings=Pe)[0]
def nl(m,O=None):
    tot=0.; kl=0.; F=[]
    for i,x in enumerate(V):
        h=m.embed_tokens(x[None]); q=[]
        for l in range(n):
            mid=at(m,l,h); h=mid+m.layers[l].mlp(m.layers[l].post_attention_layernorm(mid))
            if O is not None: h[:,0]=O[i][0][l]
            q.append(h[0,0].clone())
        f=m.norm(h)[0]; lp=torch.cat([(f[c]@E.T).log_softmax(-1).gather(1,x[1:][c][:,None]) for c in chunks(T2-1,256)]); tot-=float(lp.sum()); F.append((q,))
    return tot/(20*(T2-1)),F
L0,O_=nl(org); say(w,"original ppl",np.exp(L0))
for c in ("neurons","product"):
    for mode in ("none","energy","x1.05"):
        m=start(w); S=[m.embed_tokens(x[None]) for x in X]; Yh=[s.clone() for s in S]; be=[]; c1=[]
        for l in range(n):
            b=m.layers[l]; a=load_file(str(W7[w]/f"{l:02d}.attn.product.safetensors"))|load_file(str(W7[w]/f"seq_{c}"/f"{l:02d}.mlp.safetensors"))
            for t,v in a.items(): b.get_submodule(ch.PATHS[t]).weight.data=v.float().to(DEV)
            if mode=="none": continue
            num=den=0.; tt=0.; mids=[]; Yn=[]
            for s,y in zip(S,Yh):
                ym=at(org,l,y); yo=ym+org.layers[l].mlp(org.layers[l].post_attention_layernorm(ym)); mid=at(m,l,s); fh=b.mlp(b.post_attention_layernorm(mid)); q=yo.norm(dim=-1,keepdim=True).reciprocal(); f=((yo-mid)*q)[0,1:]; g=(fh*q)[0,1:]
                num=num+(f*g).sum(0); den=den+(g*g).sum(0); tt=tt+(f*f).sum(); mids.append((mid,fh)); Yn.append(yo)
            z=((tt/den.sum())**.5 if mode=="energy" else torch.tensor(1.05,device=DEV)).expand_as(num); b.mlp.down_proj.weight.data=b.mlp.down_proj.weight.data*z[:,None]; be.append(float(z.mean()))
            S=[mid+fh*z for mid,fh in mids]
            for s,y in zip(S,Yn): s[:,0]=y[:,0]
            Yh=Yn
        L,_=nl(m,O_); say(w,c,mode,"excess",round(L-L0,4),"ppl",round(float(np.exp(L)),3),"beta by block",np.round(be,2).tolist()); del m
