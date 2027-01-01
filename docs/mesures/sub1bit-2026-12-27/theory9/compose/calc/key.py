"""Causal link of A and B: composition factor of rounding with and without the exact KEY of position 0, every attention from block 1 on. 0.6B, 4 held-out train windows, positions 1::4, block 0's attention original.
usage: key.py single|joint arms ; arms rtn3 rtn3k rtn4 rtn4k gptqa8 gptqa8k (k = key of position 0 computed by the original matrix at run time) gptqw8 (GPTQ, k and v coded with position 0 weighted 1024 times, no run-time help). singles never run the assembly."""
from bench import *
X=train("q",32,36); n=Net("q",X); hd=n.m.layers[0].self_attn.head_dim; N=n.N; MASK=torch.triu(torch.full((T,T),float("-inf")),1)
def rot(x): a,b=x.chunk(2,-1); return torch.cat((-b,a),-1)
def group(k,h,W,rk):
    B_=n.m.layers[k//2]
    if k%2: x=B_.post_attention_layernorm(h); return (B_.mlp.act_fn(x@W["gate"].T)*(x@W["up"].T))@W["down"].T
    A=B_.self_attn; x=B_.input_layernorm(h); B=len(x); q,kk,v=(x@W[t].T for t in "qkv")
    if rk is not None: kk[:,0]=(x@rk.T)[:,0]
    s=lambda y:y.view(B,T,-1,hd); q=A.q_norm(s(q)).transpose(1,2); kk=A.k_norm(s(kk)).transpose(1,2); v=s(v).transpose(1,2); c,s_=n.P; c,s_=c[:,None],s_[:,None]
    q=q*c+rot(q)*s_; kk=kk*c+rot(kk)*s_; r=q.shape[1]//kk.shape[1]; P=((q@kk.repeat_interleave(r,1).transpose(-1,-2))/hd**.5+MASK).softmax(-1); return ((P@v.repeat_interleave(r,1)).transpose(1,2).reshape(B,T,-1))@W["o"].T
def wts(arm):
    b=arm.rstrip("k") if arm!="gptqw8" else arm; out={}
    for k in range(1,N):
        nm=ATT if k%2==0 else ("gate","up","down")
        if b.startswith("rtn"): out[k]={t:rtn(n.mod(k,t).weight.data,2**int(b[3:])) for t in nm}
        else:
            out[k]={t:v.float() for t,v in load_file(str(HERE/f"w/{k:02d}.safetensors" if k%2 else HERE/f"w/{k:02d}.attn.safetensors")).items()}
            if b=="gptqw8" and k%2==0: out[k].update({t:v.float() for t,v in load_file(str(HERE/f"w/{k:02d}.kv.safetensors")).items()})
    return out
if __name__=="__main__":
    mode,arms=sys.argv[1],sys.argv[2:]
    for arm in arms:
        W=wts(arm); K0=arm.endswith("k"); rk=lambda k:n.mod(k,"k").weight.data if K0 and k%2==0 else None; fn=HERE/f"key_{arm}.npz"; z=dict(np.load(fn)) if fn.exists() else {}
        if mode=="single":
            s=np.zeros(N); f=np.zeros((N,2))
            other=HERE/f"key_{arm[:-1] if K0 else 'gptqa8'}.npz"; oth=dict(np.load(other)) if (K0 or arm=="gptqw8") and other.exists() else None
            for k in range(1,N):
                if k%2 and oth is not None: s[k]=oth["s"][k]; f[k]=oth["f"][k]; continue
                h=n.H[k]; g=n.H[k+1]-h; e=group(k,h,W[k],rk(k))-g; q=h.norm(dim=-1,keepdim=True); u,v=(g/q)[:,1:],(e/q)[:,1:]; g2=float(u.square().sum()); f[k]=[-float((u*v).sum())/g2,float(v.square().sum())/g2]; s[k]=n.tail(k,e).mean()
            z.update(s=s,f=f); np.savez(fn,**z); d=f[:,1]-f[:,0]; say("SINGLE",arm,"S'",round(s.sum(),4),"attention",round(s[2::2].sum(),4),"MLP",round(s[1::2].sum(),4),"| delta medians attention",round(np.median(d[2::2]),3),"MLP",round(np.median(d[1::2]),3))
        else:
            h=n.H[0]
            for k in range(N): h=h+(n.g(k,h) if k==0 else group(k,h,W[k],rk(k))); h[:,0]=n.H[k+1][:,0]
            j=n.klw(h); z.update(joint=j); np.savez(fn,**z); S=z["s"].sum(); say("JOINT",arm,round(j.mean(),4),"by window",np.round(j,3).tolist(),"S'",round(S,4),"factor",round(j.mean()/S,3))
