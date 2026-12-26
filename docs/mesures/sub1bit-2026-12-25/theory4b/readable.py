"""How much of a group's fresh error f_k (compressed minus original, both on the ORIGINAL stream) is a linear function of the stream right after it.
Held-out R2, per-token weight 1/|h|^2. 24 fit half-windows of 1,024 from the training split, 6 held out. usage: readable.py q|s|b"""
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory")
from common import *
import common, carto_any as cy
w=sys.argv[1]; T=1024
sid,rev,d,n={"q":(ID,REV,H/"untrained/b1.0",28),"s":("HuggingFaceTB/SmolLM2-360M","f8027fd0eaeea54caa13c31d31b9fdc459c38b49",H/"untrained/smol1.0",32),"b":("Qwen/Qwen3-1.7B-Base","ea980cb0a6c2ae4b936e82123acc929f1cec04c1",R/"theory4b/untrained/b17",28)}[w]
common.ID,common.REV=sid,rev; org=cy.load_model(sid,rev); P=pe(org,T); t0=time.perf_counter(); import copy
cal=sb.grid(sb.split_ids(sid,rev,"train",R/"cache"),2048); C0=cal[np.random.default_rng(1).permutation(len(cal))[:18]]; F0=torch.from_numpy(np.concatenate([C0[:,:T],C0[:,T:]])); NF=30
F0=F0[:36]; y=org.embed_tokens(F0); dd=y.shape[-1]; out=[]
def grp(b,k,h): return b.self_attn(hidden_states=b.input_layernorm(h),attention_mask=None,position_embeddings=P)[0] if k==0 else b.mlp(b.post_attention_layernorm(h))
for L in range(n):
    o=org.layers[L]; b=copy.deepcopy(o)
    for g in ("mlp","attn"):
        for t,x in load_file(str(d/f"{L:02d}.{g}.coded.safetensors")).items(): b.get_submodule(ch.PATHS[t]).weight.data=x
    for k in (0,1):
        A=torch.zeros(dd,dd,dtype=torch.float64); B=A.clone(); hold=[]; ny=[]
        for i in range(0,len(y),3):
            h=y[i:i+3]; a=grp(o,k,h); f=grp(b,k,h)-a; h2=h+a; ny.append(h2); q=h2.norm(dim=-1,keepdim=True).reciprocal(); u,v=(h2*q)[:,1:].reshape(-1,dd),(f*q)[:,1:].reshape(-1,dd)
            if i<NF: A+=(u.T@u).double(); B+=(v.T@u).double()
            else: hold.append((u,v))
        y=torch.cat(ny); u,v=(torch.cat(t) for t in zip(*hold)); ev,U=torch.linalg.eigh(A); e0=float(v.square().sum()); best=max((1-float((v-u@(((B@U)/(ev.clamp_min(0)+r*ev.mean()))@U.T).float().T).square().sum())/e0,r) for r in (1e-3,1e-2,1e-1,1.))
        rad=float(((u*v).sum(-1)).square().sum())/e0; out.append((L,k,e0/len(v),best[0],best[1],rad)); np.save(f"readable_{w}.npy",np.array(out))
        print(f"[{time.perf_counter()-t0:5.0f}] {L}{'am'[k]} D {e0/len(v):.4f} readable {best[0]:.3f} ridge {best[1]} radial {rad:.3f}",flush=True)
