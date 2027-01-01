"""K, L. Learned row gains from recon before/after (W' = diag(a) W diag(b)). M. closed-form channel gains, sequential. usage: gains.py w before_dir [after_dir]"""
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory5")
from an import *
w,A=sys.argv[1],Path(sys.argv[2]).expanduser(); B=Path(sys.argv[3]).expanduser() if len(sys.argv)>3 else None; T=1024
def ld(p):
    m=start(w)
    if (p.parent/"sink").is_dir(): sink.load_sink(m,p.parent/"sink")
    sb.load_recon(m,p); return m
org=start(w); m=ld(A); n=len(org.layers); la={}; sp=lambda a,b:np.corrcoef(np.argsort(np.argsort(a)),np.argsort(np.argsort(b)))[0,1]
if B:
    m2=ld(B)
    for l in range(n):
        for t in ch.PATHS:
            x=m.layers[l].get_submodule(ch.PATHS[t]).weight.data; z=m2.layers[l].get_submodule(ch.PATHS[t]).weight.data; k=(x.abs()>1e-9)&(z.abs()>1e-9); r=torch.where(k,(z/torch.where(k,x,torch.ones_like(x))).abs().clamp_min(1e-6).log(),0*x); c=k.float(); a=torch.zeros(x.shape[0]); b=torch.zeros(x.shape[1])
            for _ in range(20): a=((r-b)*c).sum(1)/c.sum(1).clamp_min(1); b=((r-a[:,None])*c).sum(0)/c.sum(0).clamp_min(1)
            la[l,t]=(a.numpy(),b.numpy(),float((((r-a[:,None]-b)*c)**2).sum()/c.sum())**.5, float(z.norm()/x.norm()))
    nm=[k for k,_ in org.layers[0].named_parameters() if "norm" in k]
    for t in ch.PATHS: say(t,"log gain total (rows+cols mean) %.3f"%np.mean([la[l,t][0].mean()+la[l,t][1][la[l,t][1]!=0].mean() for l in range(n)]),"sd rows %.3f cols %.3f"%(np.mean([la[l,t][0].std() for l in range(n)]),np.mean([la[l,t][1].std() for l in range(n)])),"fit rms %.4f"%np.mean([la[l,t][2] for l in range(n)]),"norm ratio %.3f"%np.mean([la[l,t][3] for l in range(n)]))
    for k in nm: say(k,"mean log ratio of norm weights %.4f"%np.mean([float((m2.layers[l].get_parameter(k)/m.layers[l].get_parameter(k)).abs().clamp_min(1e-4).log().mean()) for l in range(n)]))
cal=sb.grid(sb.split_ids(*MODELS[w],"train",R/"cache"),2048); C0=cal[np.random.default_rng(5).permutation(len(cal))[:12]]; tr=torch.from_numpy(np.concatenate([C0[:,:T],C0[:,T:]])); va=torch.stack([x[:T] for x in val(w,20)][::2]); ids=torch.cat([tr,va]); NT=len(tr); P=pe_(org,T)
import copy
def grp(b,k,h): return b.self_attn(hidden_states=b.input_layernorm(h),attention_mask=None,position_embeddings=P)[0] if k==0 else b.mlp(b.post_attention_layernorm(h))
E=org.embed_tokens.weight.data; IX=torch.arange(1,T-1,6); V=slice(NT,None); ho=org.embed_tokens(ids); S={k:(m.embed_tokens(ids)) for k in ("none","gain")}; H0_=None; rho=[]
def bat(fn,h): return torch.cat([fn(c) for c in h.split(4)])
useO="sink" in str([p.name for p in A.parent.iterdir()])
for l in range(n):
    bo,bc=org.layers[l],m.layers[l]
    for k,t in ((0,"o"),(1,"down")):
        oo=bat(lambda c:grp(bo,k,c),ho); q=(ho+oo).norm(dim=-1,keepdim=True).reciprocal()
        for s in S:
            c=bat(lambda x:grp(bc,k,x),S[s])
            if s=="gain":
                u,v=(c*q)[:NT,1:],(oo*q)[:NT,1:]; g=(u*v).sum((0,1))/(u*u).sum((0,1)).clamp_min(1e-12); g=g.clamp(0,2); 
                if B: rho.append((l,k,sp(g.numpy(),la[l,t][0]),float(g.mean()),float(np.exp(la[l,t][0].mean()))))
                else: rho.append((l,k,np.nan,float(g.mean()),np.nan))
                c=c*g
            S[s]=S[s]+c
        ho=ho+oo
    if l%7==0: say(l)
def kl(h):
    a=b=0.; f,g=org.norm(ho[V][:,IX]).reshape(-1,E.shape[1]),m.norm(h[V][:,IX]).reshape(-1,E.shape[1])
    for s in chunks(len(f),128): lp=(f[s]@E.T).log_softmax(-1); a+=float((lp.exp()*(lp-(g[s]@E.T).log_softmax(-1))).sum())
    return a/len(f)
r=np.array(rho); say("KL no change %.3f, closed-form channel gains %.3f"%(kl(S["none"]),kl(S["gain"])))
if B:
    h=m2.embed_tokens(ids[V])
    for b in m2.layers: h=torch.cat([b(c,attention_mask=None,position_embeddings=P) for c in h.split(4)])
    S["st"]=torch.cat([torch.zeros(NT,*h.shape[1:]),h]); say("KL after the stage %.3f"%kl(S["st"]))
for k in (0,1): z=r[r[:,1]==k]; say(("attn o","mlp down")[k],"LS gain mean %.3f, learned mean %.3f, spearman median %.2f"%(z[:,3].mean(),np.nanmean(z[:,4]),np.nanmedian(z[:,2])),"by depth LS",z[::4,3].round(2).tolist(),"learned",z[::4,4].round(2).tolist())
