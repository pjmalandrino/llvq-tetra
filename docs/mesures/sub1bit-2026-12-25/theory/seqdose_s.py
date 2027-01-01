"""Sequential closed form, no gradient step: the untrained coded attention, gate and up of the map, `down` re-solved block by block on the
COMPRESSED stream against the original block output, then coded by the real coder. Splits 'compensation' from 'training'."""
from common import *
import common, carto_any as cy
ID,REV='HuggingFaceTB/SmolLM2-360M','f8027fd0eaeea54caa13c31d31b9fdc459c38b49'
common.ID,common.REV=ID,REV
import carto as ca, shutil
from types import SimpleNamespace
NC=26; T=2048; t0=time.perf_counter(); say=lambda *a:print(f"[{time.perf_counter()-t0:6.0f}]",*a,flush=True)
m=cy.load_model(ID,REV); org=cy.load_model(ID,REV); P=pe(m,T); cal=sb.grid(sb.split_ids(ID,REV,"train",R/"cache"),T); W=cal[np.random.default_rng(0).permutation(len(cal))[:NC]]
tmp=H/"seqd_tmp"; sb.pin_matquant(tmp); a=SimpleNamespace(bpw=1.0,seed=0,threads=4)
S=[m.embed_tokens(torch.from_numpy(w)[None]) for w in W]; Y=[s.clone() for s in S]; fit=NC-2
FIN=[]
def tailq(l,h):
    for bb in org.layers[l:]: h=bb(h,attention_mask=None,position_embeddings=P)
    return org.norm(h)[0,1::8]
def klq(h,f):
    V=org.embed_tokens.weight.T; a=(f@V).log_softmax(-1); return float((a.exp()*(a-(h@V).log_softmax(-1))).sum(-1).mean())
(H/"seqd_s").mkdir(exist_ok=True)
from safetensors.torch import save_file
for L in range(32):
    b=m.layers[L]; Y=[org.layers[L](y,attention_mask=None,position_embeddings=P) for y in Y]; w={}
    for g in ("mlp","attn"): w|=load_file(str(H/f"untrained/smol1.0/{L:02d}.{g}.coded.safetensors"))
    I=np.flatnonzero(w["gate"].abs().sum(1).numpy()>0); D0=w["down"].double()
    for t,x in w.items(): b.get_submodule(ch.PATHS[t]).weight.data=x
    C=0;Q=0;mids=[];held=[]
    for i,(s,y) in enumerate(zip(S,Y)):
        mid=s+b.self_attn(hidden_states=b.input_layernorm(s),attention_mask=None,position_embeddings=P)[0]; u=b.post_attention_layernorm(mid)[0]; z=(b.mlp.act_fn(b.mlp.gate_proj(u))*b.mlp.up_proj(u))[:,I]
        mids.append((mid,u)); r=(y-mid)[0]; q=y[0].norm(dim=-1,keepdim=True).reciprocal(); z,r=(z*q)[1:],(r*q)[1:]
        if i<fit: C=C+z.T@z/(fit*len(z)); Q=Q+r.T@z/(fit*len(z))
        else: held.append((z,r))
    C=C.double(); d0=D0[:,I]; Gr=Q.double()-d0@C; ev,U=torch.linalg.eigh(C); best=None
    cost=lambda X:sum(float((z@X.float().T-r).square().sum(1).mean()) for z,r in held)/len(held)
    c0=cost(d0)
    for e in (1e-3,1e-2,3e-2,1e-1,3e-1,1,10):
        X=d0+(Gr@U/(ev.clamp_min(0)+e*ev.mean()))@U.T; c=cost(X)
        if best is None or c<best[0]: best=(c,e,X)
    kls=[]
    for be in (0.,.5,1.):
        tmpd=torch.zeros_like(b.mlp.down_proj.weight); tmpd[:,I]=(d0+be*(best[2]-d0)).float(); b.mlp.down_proj.weight.data=tmpd; v=0
        for i in range(fit,NC):
            h=mids[i][0]+b.mlp(mids[i][1])[None]; h[:,0]=Y[i][:,0]
            if len(FIN)<2: FIN.append(tailq(L+1,Y[i]))
            v+=klq(tailq(L+1,h),FIN[i-fit])/2
        kls.append((v,be))
    be=min(kls)[1]; full=np.zeros(D0.shape); full[:,I]=(d0+be*(best[2]-d0)).numpy(); say("dose",be,[round(k,4) for k,_ in kls]); Cf=np.zeros((2560,2560)); Cf[np.ix_(I,I)]=C.numpy()
    out,_=ca.Coder(a,tmp,L).neurons({"down":full},Cf,True,0,I); dn=torch.from_numpy(out["down"]).float(); b.mlp.down_proj.weight.data=dn
    S=[]
    for (mid,u),y in zip(mids,Y): h=mid+b.mlp(u)[None]; h[:,0]=y[:,0]; S.append(h)
    dr=np.mean([float(((s-y)[0,1:].square().sum(-1)/y[0,1:].square().sum(-1)).mean()) for s,y in zip(S[fit:],Y[fit:])])
    save_file({"down":dn.contiguous()},str(H/f"seqd_s/{L:02d}.safetensors")); say(L,f"held block loss: map's down {c0:.4f} -> solved {best[0]:.4f} (ridge {best[1]}) -> coded, leaving {dr:.4f}")
shutil.rmtree(tmp)
T=1024;P=pe(m,T); X=wins(T,3,3)
def run(mm,x,O=None):
    h=mm.embed_tokens(x[None]); o=[]
    for l,b in enumerate(mm.layers):
        h=b(h,attention_mask=None,position_embeddings=P).clone()
        if O is not None: h[:,0]=O[l]
        o.append(h[:,0].clone())
    return mm.norm(h)[0],o
r=[]
for x in X: f,O=run(org,x); r.append(read(m,run(m,x,O)[0],f,x))
r=np.array(r); say("SEQ KL val/train",r[:3,0].mean().round(4),r[3:,0].mean().round(4),"CE excess",r[:3,1].mean().round(4),r[3:,1].mean().round(4)); np.savez(H/"seqd_s.npz",r=r)
