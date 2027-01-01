"""Second moments only, no KL. On the unrepaired compressed stream (E0 model) entering the MLP of block l, e = error of the stream there (all inherited + block's own
attention). Held-out R2 of e regressed on: kept coded neurons z (k), the stream x' itself (d), both. Also canonical correlations between z and x' (mean and energy
weighted = R2(x|z)), and the held-out gain of the recipe's solve against the number of fit windows (tests gain(N) = gain(inf) - c k/N). usage: decod.py q|s"""
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory")
from common import *
import carto_any as cy, common
w=sys.argv[1]; T=1024
sid,rev,d,n=(ID,REV,"b1.0",28) if w=="q" else ("HuggingFaceTB/SmolLM2-360M","f8027fd0eaeea54caa13c31d31b9fdc459c38b49","smol1.0",32)
common.ID,common.REV=sid,rev; org=cy.load_model(sid,rev); m=cy.load_model(sid,rev); P=pe(m,T)
cal=sb.grid(sb.split_ids(sid,rev,"train",R/"cache"),2048); C0=cal[np.random.default_rng(0).permutation(len(cal))[:36]]; F0=torch.from_numpy(np.concatenate([C0[:,:T],C0[:,T:]])); N=len(F0); H0=8; NF=[8,16,32,64]
for L in range(n):
    for g in ("mlp","attn"):
        for t,x in load_file(str(H/f"untrained/{d}/{L:02d}.{g}.coded.safetensors")).items(): m.layers[L].get_submodule(ch.PATHS[t]).weight.data=x
f=lambda b,h:b(h,attention_mask=None,position_embeddings=P); att=lambda b,h:h+b.self_attn(hidden_states=b.input_layernorm(h),attention_mask=None,position_embeddings=P)[0]
by=lambda fn,h:torch.cat([fn(c) for c in h.split(4)])
y=org.embed_tokens(F0); u=y.clone(); t0=time.perf_counter(); out=[]
def reg(A,B,c,b,ridge=1e-2):
    ev,U=torch.linalg.eigh(A); X=(B@U/(ev.clamp_min(0)+ridge*ev.mean()))@U.T; return X
for L in range(n):
    o,b=org.layers[L],m.layers[L]
    if L%3==0 or L==n-1:
        I=(b.mlp.down_proj.weight.abs().sum(0)>0).nonzero()[:,0]; D0=b.mlp.down_proj.weight[:,I]; k=len(I); dd=y.shape[-1]
        acc=[[0]*N for _ in range(4)]; ZZ=0; snap={}; hold=[]
        SM=0
        for i in range(N):
            mo=att(o,y[i:i+1]); mc=att(b,u[i:i+1]); v=b.post_attention_layernorm(mc)[0]; z=(b.mlp.act_fn(b.mlp.gate_proj(v))*b.mlp.up_proj(v))[:,I]; y1=mo+o.mlp(o.post_attention_layernorm(mo))
            q=y1[0].norm(dim=-1,keepdim=True).reciprocal(); z,x,e,r=[(t*q)[1:] for t in (z,mc[0],(mc-mo)[0],(y1-mc)[0])]
            if i>=N-H0: hold.append((z,x,e,r)); continue
            j=torch.cat([z,x],1); tg=torch.cat([e,r],1); SM=SM+torch.cat([j,tg],1).T@torch.cat([j,tg],1)/T
            if i+1 in NF: snap[i+1]=(SM/(i+1)).double().clone()
        z,x,e,r=[torch.cat(t) for t in zip(*hold)]; S=snap[64]; iz=slice(0,k); ix=slice(k,k+dd); ie=slice(k+dd,k+2*dd); ir=slice(k+2*dd,k+3*dd); ij=slice(0,k+dd)
        def R2(sl,Xh,tsl,Yh,rd=1e-2): W=reg(S[sl,sl],S[tsl,sl],0,0,rd).float(); return 1-float((Yh-Xh@W.T).square().sum()/Yh.square().sum())
        re=[max(R2(a,h,ie,e,rd) for rd in (1e-3,1e-2,1e-1)) for a,h in ((iz,z),(ix,x),(ij,torch.cat([z,x],1)))]; rx=R2(iz,z,ix,x,1e-3)
        cx=S[ix,ix]; lx=torch.linalg.cholesky(cx+1e-4*cx.diagonal().mean()*torch.eye(dd)); lz=torch.linalg.cholesky(S[iz,iz]+1e-3*S[iz,iz].diagonal().mean()*torch.eye(k)); K=torch.linalg.solve_triangular(lz,S[iz,ix],upper=False); K=torch.linalg.solve_triangular(lx,K.T,upper=False); cc=float((torch.linalg.svdvals(K)**2).mean())
        c0=float((r-z@D0.T).square().sum(1).mean()); gN=[]
        for nf in NF:
            s=snap[nf]; G=s[ir,iz]-D0.double()@s[iz,iz]; ev,U=torch.linalg.eigh(s[iz,iz])
            gN.append([1-float((r-z@(D0+((G@U/(ev.clamp_min(0)+rd*ev.mean()))@U.T).float()).T).square().sum(1).mean())/c0 for rd in (1e-6,1e-2,1e-1)])
        row=[L,k,float(e.square().sum(1).mean()),c0,*re,rx,cc,*np.array(gN).ravel()]; out.append(row); np.save(f"/Users/pjmalandrino/llvq-sub1bit-runs/theory2/decod_{w}.npy",np.array(out))
        print(f"[{time.perf_counter()-t0:5.0f}] {L} k {k} |e|2 {row[2]:.4f} loss {c0:.4f} | R2(e|z) {re[0]:.3f} R2(e|x) {re[1]:.3f} R2(e|z,x) {re[2]:.3f} | R2(x|z) {rx:.4f} mean cancorr2 {cc:.3f} | gain by N windows (ridge 0,.01,.1)",{a:np.round(g,3).tolist() for a,g in zip(NF,gN)},flush=True)
    y=by(lambda h:f(o,h),y); u=by(lambda h:f(b,h),u); u[:,0]=y[:,0]
