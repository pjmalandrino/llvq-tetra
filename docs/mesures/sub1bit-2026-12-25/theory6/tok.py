"""Token share of each group's fresh error: pairs of equal tokens at different places. usage: tok.py w"""
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory5")
from an import *
w=sys.argv[1]; T=1024; org=start(w); m=start(w); put(m,sorted(SPL[w].glob("*.coded.safetensors"))); N=2*len(org.layers); P=pe_(org,T)
def out(M,k,h):
    b=M.layers[k//2]; return b.self_attn(hidden_states=b.input_layernorm(h),attention_mask=None,position_embeddings=P)[0] if k%2==0 else b.mlp(b.post_attention_layernorm(h))
cal=sb.grid(sb.split_ids(*MODELS[w],"train",R/"cache"),2048); C0=cal[np.random.default_rng(1).permutation(len(cal))[:18]]; F0=torch.from_numpy(np.concatenate([C0[:,:T],C0[:,T:]])); y=org.embed_tokens(F0); ids=F0[:,1:].reshape(-1); u,inv=ids.unique(return_inverse=True); cn=torch.bincount(inv).float(); ok=cn>1; res=[]
for k in range(N):
    ny=[]; fs=[]; os_=[]
    for i in range(0,36,3): h=y[i:i+3]; a=out(org,k,h); f=out(m,k,h)-a; h2=h+a; ny.append(h2); q=h2.norm(dim=-1,keepdim=True).reciprocal(); fs.append((f*q)[:,1:]); os_.append((a*q)[:,1:])
    y=torch.cat(ny); r=[]
    for z in (fs,os_):
        z=torch.cat(z).reshape(len(ids),-1); mu=z.mean(0); z=z-mu; s2=torch.zeros(len(u)).index_add_(0,inv,z.square().sum(1)); S=torch.zeros(len(u),z.shape[1]).index_add_(0,inv,z).square().sum(1); pr=((S-s2)/(cn*(cn-1)))[ok]; r.append(float((pr*cn[ok]).sum()/s2[ok].sum())); r.append(float(mu.square().sum()*len(z)/(s2.sum()+mu.square().sum()*len(z))))
    res.append([k]+r)
res=np.array(res); np.save(f"tok_{w}.npy",res); say(w,"token share of the error (centred), share of the mean error, same two for the group's own output"); say("block 0 attn",res[0,1:].round(2),"mlp",res[1,1:].round(2)); say("others median attn",np.median(res[2::2,1:],0).round(2),"mlp",np.median(res[3::2,1:],0).round(2)); say("attn",res[::2,1].round(2).tolist()); say("mlp",res[1::2,1].round(2).tolist())
