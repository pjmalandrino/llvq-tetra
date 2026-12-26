"""Single-source readability on the ORIGINAL stream. For block l the MLP is the map's compressed one (kept neurons I, coded gate/up, map's down D0).
Sources of error reaching it: none; attn (block l's own attention replaced); prev (block l-1's MLP replaced, attention of l original).
Closed-form correction Delta_src = D*(src)-D*(none), same ridge, fit on 16 train windows; so what is measured is the repair of the SOURCE only,
not of the code noise or of the cut. L2 (held-out, 2 windows, map's token weights) and KL through the original tail (six windows). usage: pair.py q|s"""
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory")
from common import *
import carto_any as cy, common
w=sys.argv[1]; T=1024
sid,rev,d,n=(ID,REV,"b1.0",28) if w=="q" else ("HuggingFaceTB/SmolLM2-360M","f8027fd0eaeea54caa13c31d31b9fdc459c38b49","smol1.0",32)
common.ID,common.REV=sid,rev
org=cy.load_model(sid,rev); m=cy.load_model(sid,rev); P=pe(m,T); X=torch.stack(wins(T,3,3)); V=org.embed_tokens.weight.T; t0=time.perf_counter()
cal=sb.grid(sb.split_ids(sid,rev,"train",R/"cache"),2048); C0=cal[np.random.default_rng(0).permutation(len(cal))[:18]]; F0=torch.from_numpy(np.concatenate([C0[:,:T],C0[:,T:]])); NF=len(F0); held=4  # 36 half windows, 32 fit
for L in range(n):
    for g in ("mlp","attn"):
        for t,x in load_file(str(H/f"untrained/{d}/{L:02d}.{g}.coded.safetensors")).items(): m.layers[L].get_submodule(ch.PATHS[t]).weight.data=x
f=lambda b,h:b(h,attention_mask=None,position_embeddings=P)
att=lambda b,h:h+b.self_attn(hidden_states=b.input_layernorm(h),attention_mask=None,position_embeddings=P)[0]
def zz(b,mid): v=b.post_attention_layernorm(mid); return b.mlp.act_fn(b.mlp.gate_proj(v))*b.mlp.up_proj(v)
def tail(l,h):
    for b in org.layers[l:]: h=f(b,h)
    return org.norm(h)[:,1:-1:4]
by=lambda fn,h:torch.cat([fn(c) for c in h.split(4)])
y=org.embed_tokens(X); Yc=org.embed_tokens(F0); La=(tail(0,y)@V).log_softmax(-1); Pa=La.exp()
kl=lambda h:(Pa*(La-(h@V).log_softmax(-1))).sum(-1).mean(1).numpy()
pv=pvc=None; out=[]
for L in range(n):
    o,b=org.layers[L],m.layers[L]; y1=f(o,y); Y1=by(lambda h:f(o,h),Yc); I=(b.mlp.down_proj.weight.abs().sum(0)>0).nonzero()[:,0]; D0=b.mlp.down_proj.weight[:,I].double()
    src={"none":(lambda h,p:att(o,h)),"attn":(lambda h,p:att(b,h)),"prev":(lambda h,p:att(o,p))}
    q=Y1.norm(dim=-1,keepdim=True).reciprocal(); sol={}; base={}; st={}
    for k,mid in src.items():
        if k=="prev" and pv is None: continue
        C=G=0; hz=[]
        for i in range(0,NF,4):
            M=mid(Yc[i:i+4],None if pvc is None else pvc[i:i+4]); z=zz(b,M)[...,I]*q[i:i+4]; r=(Y1[i:i+4]-M)*q[i:i+4]; z,r=z[:,1:].reshape(-1,len(I)),r[:,1:].reshape(-1,Y1.shape[-1])
            if i<NF-held: C=C+z.T@z/((NF-held)*(T-1)); G=G+r.T@z/((NF-held)*(T-1))
            else: hz=(z,r)
        C=C.double(); ev,U=torch.linalg.eigh(C); S={e:D0+((G.double()-D0@C)@U/(ev.clamp_min(0)+e*ev.mean()))@U.T for e in (3e-2,1e-1,3e-1)}
        sol[k]=S; st[k]=hz
    cost=lambda k,D:float((st[k][0]@D.float().T-st[k][1]).square().sum(1).mean())
    c0=cost("none",D0); row=[c0]; msg=f"none {c0:.4f}"
    A=lambda k:src[k](y,pv)
    h=A("none")+zz(b,A("none"))[...,I]@D0.float().T; h[:,0]=y1[:,0]; k0=kl(tail(L+1,h)); row.append(k0); msg+=f" KL {k0.mean():.4f}"
    for k in ("attn","prev"):
        if k not in sol: row+=[np.nan,np.nan,0*k0,0*k0]; continue
        cb=cost(k,D0); e=min(sol[k],key=lambda e:cost(k,D0+sol[k][e]-sol["none"][e])); D=D0+sol[k][e]-sol["none"][e]; ca=cost(k,D)
        M=A(k); Z=zz(b,M)[...,I]; ks=[]
        for DD in (D0,D):
            h=M+Z@DD.float().T; h[:,0]=y1[:,0]; ks.append(kl(tail(L+1,h)))
        row+=[cb,ca,*ks]; msg+=f" | {k} L2 {cb-c0:.4f} removed {(cb-ca)/(cb-c0):.3f} KL+ {(ks[0]-k0).mean():.4f} removed {(ks[0]-ks[1]).mean()/(ks[0]-k0).mean():.3f} (ridge {e})"
    out.append(np.concatenate([np.atleast_1d(np.asarray(r,float)) for r in row])); np.save(f"pair_{w}.npy",np.array(out))
    M=att(o,y); pv=M+m.layers[L].mlp(o.post_attention_layernorm(M)); pv[:,0]=y1[:,0]
    def pr(h): M=att(o,h); return M+b.mlp(o.post_attention_layernorm(M))
    pvc=by(pr,Yc); pvc[:,0]=Y1[:,0]; y,Yc=y1,Y1
    print(f"[{time.perf_counter()-t0:5.0f}] {L} {msg}",flush=True)
