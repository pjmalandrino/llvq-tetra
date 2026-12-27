"""The contestants on the duel bench. v3.py is synth's, unchanged. v4 is written from v4/V4.md.
Choices V4.md leaves open, fixed here before any joint: probe scales .5, 1, 2 of the law's own predicted displacement (train windows); t = mean over tokens (position 0 out) of |d|^2/|h|^2; c and r2 are interpolated linearly in t between the two nearest scales,
with the exact point t = 0, c = 1, r2 = 1 as the lowest one; above scale 2 clamp and flag. Q' is the one read at scale 1. c and r2 are one number a group (energy weighted, state-normalised, as v3's probe reports them), the fresh part follows |eps| position by position."""
import sys,hashlib,subprocess; import v3 as v3_; from v3 import *; import law; from gq import rtng
_fq=law.fitQ; MEMO={}
def _memo(k,h,g):
    if k not in MEMO: MEMO[k]=_fq(k,h,g)
    return MEMO[k]
v3_.fitQ=_memo
tt=lambda d,h:float((d.square().sum(-1)/h.square().sum(-1))[:,1:].mean())
def sh(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def date(): return subprocess.getoutput("date")
def whash():
    x=hashlib.sha256()
    for l in range(N//2):
        for t in ("q","k","v","o","gate","up","down"): x.update(b.m.layers[l].get_submodule(ch.PATHS[t]).weight.data.cpu().numpy().tobytes())
    return x.hexdigest()
def rtn1(W,n):                                                       # synth2/bench2.py rtn, one step a row, for the bench check on a SEEN arm only
    STEP={2:1.596,3:1.224,4:.9957,8:.586,16:.3352}; r=W.square().mean(1,keepdim=True).sqrt(); best=None
    for g in torch.linspace(.4,3,60).tolist():
        s=STEP[n]*g*r; Q=(torch.clamp(torch.floor(W/s),-(n//2),n//2-1)+.5)*s; e=(W-Q).square().sum(1,keepdim=True)
        if best is None: best=[e,Q]
        else: u=e<best[0]; best=[torch.where(u,e,best[0]),torch.where(u,Q,best[1])]
    return best[1]
def setarm(kind):
    """kind: r3x1.25 grouped rounding (bits, step multiplier) ; g3s0 ... GPTQ weights in w/<model>_<kind> ; one8 (one step a row, 8 levels) ; or a 1-bit container of synth ; n0.5, p1.0 containers built by build_sub1.py at that rate"""
    b.kind=kind
    if kind in KD: b.load(b.AT,"x"); geo.arm(b,kind); return
    b.amp=np.ones(N); b.amp[0]=0; b.e={}
    for k in range(N):
        o,m=b.org.layers[k//2],b.m.layers[k//2]; sub=kind[0] in "np"; x=load_file(str(SY/f"w/{w}_{kind}"/(f"{k//2:02d}.safetensors" if not sub else f"{k//2:02d}.attn.product.safetensors" if k%2==0 else f"{k//2:02d}.mlp.{dict(n='neurons',p='product')[kind[0]]}.safetensors"))) if (kind[0]=="g" or sub) and k else None
        for t in ("q","k","v","o") if k%2==0 else ("gate","up","down"):
            W0=o.get_submodule(ch.PATHS[t]).weight.data; m.get_submodule(ch.PATHS[t]).weight.data=(W0 if k==0 else x[t].to(DEV) if x is not None else rtng(W0,int(kind[1]),float(kind[3:])) if kind[0]=="r" else rtn1(W0,int(kind[3:]))).clone()
        b.e[k]=b.raw(b.m,k,b.H[k])-b.raw(b.org,k,b.H[k])
def singles():
    s=np.zeros((N,NW))
    for k in range(1,N): b.single(k,b.amp[k]); s[k]=b.last
    return s
SC=(1.,.5,2.)
def fit4():
    h=b.org.embed_tokens(X); d=torch.zeros_like(h); out={}; g4=torch.Generator(device=DEV).manual_seed(41)
    for k in range(N):
        ob=lambda y:bat(lambda x:b.raw(b.org,k,x),y); g=ob(h)
        if b.amp[k]==0: d=z0(d+ob(h+d)-g); h=h+g; continue
        p=_memo(k,h,g); c=coder(k); e0=c(h)-g; q=h.norm(dim=-1,keepdim=True); eps=e0+g@p["Q"].T-p["b"]*q; o=dict(Q=p["Q"],b=p["b"],L=p["L"]/p["kapM"]**.5,Qp=None); y=d+e0; ep0=flat(eps/q); xx=float(ep0.square().sum())
        if float(d.square().sum())>0:
            pr=[(0.,1.,1.)]
            for s in SC:
                G=ob(h+s*d)-g; r=c(h+s*d)-g-G-e0; Z,res,r2=ridge(flat(G/q),flat(r/q)); ep1=flat((eps+r-G@Z.T)/q); pr.append((tt(s*d,h),float((ep0*ep1).sum())/xx,float(ep1.square().sum())/xx))
                if s==1.: o["Qp"]=-Z; G1=G; c1,r1=pr[-1][1:]
            o["probe"]=np.array(sorted(pr)); y=y+G1-G1@o["Qp"].T+(c1-1)*eps+max(r1-c1*c1,0)**.5*eps.norm(dim=-1,keepdim=True)*(torch.randn(G1.shape,generator=g4,device=DEV)@o["L"].T)
        else: y=y+ob(h+d)-g
        out[k]=o; d=z0(y); h=h+g
    return out
def cr(o,t):
    p=o["probe"]; return float(np.interp(t,p[:,0],p[:,1])),float(np.interp(t,p[:,0],p[:,2])),t>p[-1,0]
def zk(k,j): return torch.randn(b.H[k].shape,generator=torch.Generator(device=DEV).manual_seed(1000*(j+1)+k),device=DEV)
FLAG=set()
def parts4(k,x,P4):
    """v4's I at group k and inherited error x: mean part, fresh amplitude by position, G, eps"""
    H=b.H[k]; g=b.H[k+1]-H; G=b.raw(b.org,k,H+x)-g; o=P4[k]; eps=fr(k)+g@o["Q"].T-o["b"]*H.norm(dim=-1,keepdim=True); c,r2,fl=cr(o,tt(x,H))
    if fl: FLAG.add(k)
    return G,-(G@o["Qp"].T)+(c-1)*eps,max(r2-c*c,0)**.5*eps.norm(dim=-1,keepdim=True),eps,c,r2
LAWS=("K0","added","v1","F","v3","v4"); DR=2
def step(n,k,x,P3,P4,z):
    H=b.H[k]; g=b.H[k+1]-H
    if b.amp[k]!=0 and n!="K0" and P3[k]["Qp"] is not None:
        if n=="v3": return step3(k,x,P3,True,"m",z)
        if n=="v4": G,mu,a,_,_,_=parts4(k,x,P4); return z0(x+G+fr(k)+mu+a*(z@P4[k]["L"].T))
        G=b.raw(b.org,k,H+x)-g; o=P3[k]; eps=fr(k)+g@o["Q"].T-o["b"]*H.norm(dim=-1,keepdim=True); g2=g.square().sum(-1,keepdim=True); y=x+G+fr(k)
        if n=="added": y=y-G@o["Qp"].T+mem(o,eps,G,g,z,"m")-mem(o,eps,G,g,z,"f")
        else:
            rho=(g*G).sum(-1,keepdim=True)/g2; a2=G.square().sum(-1,keepdim=True)
            if n=="v1": p=MEMO[k]; y=y-G@p["Q"].T+rho*eps+(a2-rho.square()*g2).clamp_min(0).sqrt()*(z@p["L"].T)
            if n=="F": y=y-G@o["Qp"].T+rho*eps+(a2/g2-rho.square()).clamp_min(0).sqrt()*eps.norm(dim=-1,keepdim=True)*(z@o["L"].T)
        return z0(y)
    y=x+b.raw(b.org,k,H+x)-g
    return z0(y+fr(k) if b.amp[k]!=0 else y)
def trainassembly():
    o=[]
    for i in range(0,len(X),8):
        h=b.org.embed_tokens(X[i:i+8]); h0=h
        for k in range(N): o0=h0+b.raw(b.org,k,h0); h=h+cod(k)(h); h[:,0]=o0[:,0]; h0=o0
        A,B=b.fin(h0),b.fin(h)
        for c in chunks(len(A),128): p,q=(A[c]@b.E.T).log_softmax(-1),(B[c]@b.E.T).log_softmax(-1); o.append((p.exp()*(p-q)).sum(-1))
    return torch.cat(o).cpu().double().numpy().reshape(len(X),-1).mean(1)
def ceiling():
    g=torch.Generator().manual_seed(5); r=0.; f2=b.f[torch.randperm(len(b.f),generator=g).to(DEV)]
    for c,lp in zip(chunks(len(b.f),128),b.lp): lp=lp.float(); r+=float((lp.exp()*(lp-(f2[c]@b.E.T).log_softmax(-1))).sum())
    return r/len(b.f)
