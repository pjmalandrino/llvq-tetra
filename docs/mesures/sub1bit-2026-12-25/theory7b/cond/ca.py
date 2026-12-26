"""subset, shuffled, permuted refits; matched. Then natural-knob refits on the original or the compressed stream."""
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory7b/ortho")
import olib; from olib import *
olib.OO=R/"theory7b"/"cond"; b=Arms("q"); b.tag="ca"; b.res={}; n=b.n; part=sys.argv[1]
cal=sb.grid(sb.split_ids(*MODELS["q"],"train",R/"cache"),2048); X=torch.stack([torch.from_numpy(x[:T].copy()) for x in cal[np.random.default_rng(3).permutation(len(cal))[:24]]]).to(DEV).long()
mlpz=lambda x,u:b.org.layers[0].mlp.act_fn(u@x["gate"].T)*(u@x["up"].T)
def ls(A,B,J): A,B=A[J][:,J],B[:,J]; return torch.linalg.solve(A+1e-2*A.diagonal().mean()*torch.eye(len(J),dtype=torch.float64),B.T).T
def fits(raw,shares,extra=True):
    """correction D for each arm from the original stream, and the share of the L2 residual returned"""
    h=b.org.embed_tokens(X); out={}; E2={}; g=torch.Generator().manual_seed(7)
    for l in range(n):
        h=torch.cat([h[i:i+8]+b.raw(b.org,2*l,h[i:i+8]) for i in range(0,24,8)]); blk=b.org.layers[l]; u=blk.post_attention_layernorm(h); y=torch.cat([blk.mlp(u[i:i+8]) for i in range(0,24,8)]); q=(h+y).norm(dim=-1,keepdim=True).reciprocal(); h=h+y; x=raw[l]; A=B=Bs=0.; rr=0.
        for i in range(24):
            z=mlpz(x,u[i])[1:]; r=((y[i][1:]-z@x["down"].T)*q[i][1:]); zq=z*q[i][1:]; A=A+zq.T@zq; B=B+r.T@zq; Bs=Bs+r.T@zq[torch.randperm(len(zq),generator=g).to(DEV)]; rr+=float(r.square().sum())
        A,B,Bs=[t.cpu().double() for t in(A,B,Bs)]; I=torch.where(x["down"].abs().sum(0).cpu()>0)[0]; p=I[torch.randperm(len(I),generator=g)]
        ar={f"s{s}":(B,p[:int(round(s*len(I)))].sort()[0]) for s in shares}
        if extra: ar["shuf"]=(Bs,I)
        for nm,(BB,J) in ar.items():
            S=ls(A,BB,J); D=torch.zeros(x["down"].shape,dtype=torch.float64); D[:,J]=S; out.setdefault(nm,[]).append(D.float()); E2.setdefault(nm,[]).append((float(2*(D*B).sum()-((D@A)*D).sum()),rr))
        if extra: D=torch.zeros_like(out["s1.0"][-1]); D[:,I]=out["s1.0"][-1][:,p]; out.setdefault("perm",[]).append(D); Dd=D.double(); E2.setdefault("perm",[]).append((float(2*(Dd*B).sum()-((Dd@A)*Dd).sum()),rr))
    return out,{k:float(np.sum([a/c for a,c in v])/n) for k,v in E2.items()}
add=lambda raw,D:[{**x,"down":x["down"]+d.to(DEV)} for x,d in zip(raw,D)]
say("start")
if part=="match":
    for nm,kind,a0 in (("del","rdel",.8),("noise","gaus5",.9)):
        raw=b.weights(kind); o,e=fits(raw,(.25,.5,.75,1.)); say(nm,"share of L2 residual returned",{k:round(v,3) for k,v in e.items()})
        for k in ("s1.0","s0.25","s0.5","shuf","perm","s0.75"): b.run(f"{nm}_{k}",add(raw,o[k]),np.full(b.N,a0 if k[0]=="s" and k!="shuf" else .55),extra="L2 returned %.3f"%e[k])
else:
    for kind,x0 in (("del",.2),("noise",.23)):
        raw=[]
        for l in range(n):
            o={t:b.org.layers[l].get_submodule(ch.PATHS[t]).weight.data for t in TS}; g=torch.Generator().manual_seed(1000+l)
            if kind=="del": d=o["down"].clone(); d[:,torch.randperm(d.shape[1],generator=g).to(DEV)[:int(round(x0*d.shape[1]))]]=0; raw.append({**o,"down":d})
            else: raw.append({t:v+x0*v.norm()/(v.numel()**.5)*torch.randn(v.shape,generator=g).to(DEV) for t,v in o.items()})
        b.run(kind+"_raw",raw,match=False); o,e=fits(raw,(1.,),False); b.run(kind+"_orig",add(raw,o["s1.0"]),match=False,extra="L2 returned %.3f"%e["s1.0"])
        # compressed stream: attention products, block 0's attention original, first position restored
        h=b.org.embed_tokens(X); s=h.clone(); new=[]
        for l in range(n):
            f=lambda M,k,v:torch.cat([b.raw(M,k,v[i:i+8]) for i in range(0,24,8)])
            hm=h+f(b.org,2*l,h); y=hm+f(b.org,2*l+1,hm); sm=s+f(b.org if l==0 else b.m,2*l,s); sm[:,0]=hm[:,0]; u=b.org.layers[l].post_attention_layernorm(sm); x=raw[l]; q=y.norm(dim=-1,keepdim=True).reciprocal(); A=B=0.
            for i in range(24): z=mlpz(x,u[i])[1:]; r=((y[i]-sm[i])[1:]-z@x["down"].T)*q[i][1:]; zq=z*q[i][1:]; A=A+zq.T@zq; B=B+r.T@zq
            A,B=A.cpu().double(),B.cpu().double(); I=torch.where(x["down"].abs().sum(0).cpu()>0)[0]; D=torch.zeros(x["down"].shape); D[:,I]=ls(A,B,I).float(); w2={**x,"down":x["down"]+D.to(DEV)}; new.append(w2)
            s=torch.cat([sm[i:i+8]+mlpz(w2,u[i:i+8])@w2["down"].T for i in range(0,24,8)]); s[:,0]=y[:,0]; h=y
        b.run(kind+"_comp",new,match=False)
