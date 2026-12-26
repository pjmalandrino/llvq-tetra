"""Which order of the error is readable? Unrepaired streams LL (order 1), LH (linear, compressed Jacobian), FR (exact). At chosen blocks: R^2 (held-out) of the residual
r = -(d_mid + D0 dz) on the kept coded activations taken on the original stream (z) or on the stream's own (z'). usage: read.py q|s"""
from lrlib import *
w=sys.argv[1]; NF=20; m=start(w); T=1024; P=pe(m,T); O,A=splices(m,w); n=len(O)
cal=sb.grid(sb.split_ids(common.ID,common.REV,"train",R/"cache"),2048); W=cal[np.random.default_rng(0).permutation(len(cal))[:NF+4]]
h=[m.embed_tokens(torch.from_numpy(x[:T])[None]) for x in W]; K=("LL","LH","FR"); d=[{k:torch.zeros_like(x) for k in K} for x in h]
at={1,3,6,10,14,20,n-2}; res=lambda o,g:(lambda y:y+o.attn(y,P)) if g=="attn" else (lambda y:y+o.mlp(y))
for L in range(n):
    o,a=O[L],A[L]; I=a.W["gate"].abs().sum(1)>0; D0=a.W["down"][:,I]; b=a.swap({"gate":a.W["gate"][I],"up":a.W["up"][I]}); st=[]
    for g in ("attn","mlp"):
        f,fh=res(o,g),res(a,g)
        if g=="mlp" and (L in at or L==0): 
            for x,q in zip(h,d):
                s=f(x)[0].square().sum(-1,keepdim=True).rsqrt(); z=b.z(x)[0]
                dz={"LL":J(b.z,x,q["LL"])[0],"LH":J(b.z,x,q["LH"])[0],"FR":b.z(x+q["FR"])[0]-z}; st.append((s,z,{k:-(q[k][0]+dz[k]@D0.T) for k in K},{k:z+dz[k] for k in K},x[0]))
        for i,x in enumerate(h):
            y=f(x); e=fh(x)-y; q=d[i]; d[i]=dict(LL=J(f,x,q["LL"])+e,LH=J(fh,x,q["LH"])+e,FR=fh(x+q["FR"])-y); h[i]=y
            for v in d[i].values(): v[:,0]=0
    if st:
        out=[]
        for k,reg in (("LL","z"),("LH","z"),("FR","z"),("LL","z'"),("FR","z'")):
            Z=lambda t:((t[1] if reg=="z" else t[3][k])*t[0])[1:]; Y=lambda t:(t[2][k]*t[0])[1:]
            C=sum(Z(t).T@Z(t) for t in st[:NF]).double(); B=sum(Y(t).T@Z(t) for t in st[:NF]).double(); ev,U=torch.linalg.eigh(C); best=-9
            for e in (1e-2,3e-2,.1,.3,1,3):
                X=((B@U/(ev.clamp_min(0)+e*ev.mean()))@U.T).float(); v=1-float(sum((Y(t)-Z(t)@X.T).square().sum() for t in st[NF:])/sum(Y(t).square().sum() for t in st[NF:])); best=max(best,v)
            out.append(f"{k} on {reg} {best:.3f}")
        cor=float(np.mean([((t[2]["LL"]*t[2]["FR"]).sum(-1)/t[2]["LL"].norm(dim=-1)/t[2]["FR"].norm(dim=-1))[1:].mean() for t in st])); en=[float(np.mean([((t[2][k]*t[0])[1:].square().sum(-1)).mean() for t in st])) for k in K]; md=[float(np.mean([((t[2][k]*t[0])[1:].square().sum(-1)).median() for t in st])) for k in K]
        say(w,L," | ".join(out),"| cos(LL,FR) %.2f"%cor,"energy",np.round(en,3),"median",np.round(md,3))
