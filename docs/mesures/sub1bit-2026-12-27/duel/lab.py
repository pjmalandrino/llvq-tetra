"""Fits of a container (each coded group ALONE), the law's steps, the exact ledgers. Import after argv/SYM is set. PN: static law (randvs/law.py). PR: probed law (randvs/law3.py)."""
from core import *
FD=SY/"w/fits"; FD.mkdir(exist_ok=True)
def ridge(uc,vc):       # randvs/law3.py, copied
    n1=len(uc)*3//4; A=dbl(uc[:n1].T@uc[:n1]); B=dbl(vc[:n1].T@uc[:n1]); ev,U=torch.linalg.eigh(A); BU=B@U; best=None
    for r in (1e-5,1e-4,1e-3,1e-2,1e-1,1.):
        Z=((BU/(ev.clamp_min(0)+r*ev.mean()))@U.T).float().to(DEV); res=vc[n1:]-uc[n1:]@Z.T; E=float(res.square().sum())
        if best is None or E<best[0]: best=(E,Z,res)
    return best[1],best[2],1-best[0]/float(vc[n1:].square().sum())
def chol(C): ev_,U_=torch.linalg.eigh((C+C.T)/2); return (U_*ev_.clamp_min(0).sqrt()).float().to(DEV)
def fits(kind,probe=True):
    """train windows only, every coded group alone: on the original stream (static), and displaced by half the error the ORIGINAL network carries (probe)"""
    fn=FD/f"{w}_{kind}.pt"
    if fn.exists(): return torch.load(fn,map_location=DEV)
    h=b.org.embed_tokens(X); h=h+bat(lambda x:b.raw(b.org,0,x),h); dp=torch.zeros_like(h); P={}
    for k in range(1,N):
        g=bat(lambda x:b.raw(b.org,k,x),h); p=fitQ(k,h,g); 
        if probe:
            c=coder(k); e0=c(h)-g; G0=bat(lambda x:b.raw(b.org,k,x),h+dp)-g
            if k>1:
                hp=h+.5*dp; Gp=bat(lambda x:b.raw(b.org,k,x),hp)-g; rp=c(hp)-g-Gp-e0; q=h.norm(dim=-1,keepdim=True); u,v=flat(Gp/q),flat(rp/q); Z,res,r2=ridge(u,v)
                p.update(Qr=-Z,Lr=chol(dbl(res.T@res/float(u[len(u)*3//4:].square().sum()))),r2p=r2,qp=-float((u*v).sum()/u.square().sum()))
            dp=dp+G0+e0; dp[:,0]=0
        P[k]=p; h=h+g
    torch.save(P,fn); return P
def lawstep(k,x,P,mode,z=None):
    """G and the parts of the law's answer r at inherited error x"""
    H=b.H[k]; g0=b.H[k+1]-H; G=b.raw(b.org,k,H+x)-g0; p=P[k]; g2=g0.square().sum(-1,keepdim=True); a2=G.square().sum(-1,keepdim=True); z=rnd(G.shape) if z is None else z
    if mode=="PR" and "Qr" in p: return G,dict(Q=-(G@p["Qr"].T),noise=a2.sqrt()*(z@p["Lr"].T))
    f=float(b.amp[k])*b.e[k]; eps=f+g0@p["Q"].T-p["b"]*H.norm(dim=-1,keepdim=True); rho=(g0*G).sum(-1,keepdim=True)/g2; am=(a2-rho.square()*g2).clamp_min(0).sqrt()
    return G,dict(Q=-(G@p["Q"].T),rho=rho*eps,noise=am*(z@p["L"].T))
def z0(x): x=x.clone(); x[:,0]=0; return x
def cod(k):
    a=float(b.amp[k]); return (lambda h:b.raw(b.m,k,h)) if a==1 else (lambda h:b.raw(b.org,k,h)) if a==0 else (lambda h:a*b.raw(b.m,k,h)+(1-a)*b.raw(b.org,k,h))
def fr(k): return float(b.amp[k])*b.e[k]
def ans(k,x): return float(b.amp[k])*(b.raw(b.m,k,b.H[k]+x)-b.raw(b.org,k,b.H[k]+x))-fr(k)     # true extra answer
def stream(P=None,mode="T"):
    """inherited errors d_0..d_N and, for a law, its parts"""
    d=[torch.zeros_like(b.H[0])]; parts=[None]*N
    for k in range(N):
        x=d[-1]
        if b.amp[k]==0: d.append(z0(x+b.raw(b.org,k,b.H[k]+x)-(b.H[k+1]-b.H[k]))); continue
        if mode=="T": d.append(z0(x+cod(k)(b.H[k]+x)-(b.H[k+1]-b.H[k])))
        elif mode=="K0": d.append(z0(x+b.raw(b.org,k,b.H[k]+x)-(b.H[k+1]-b.H[k])+fr(k)))
        else: G,r=lawstep(k,x,P,mode); parts[k]=r; d.append(z0(x+G+fr(k)+sum(r.values())))
    return d,parts
def ledger(d,src,carrier,q=8,base=None):
    """exact ledger on [H+base, H+base+(d-base)]: src(k) gives {name: vector}; carrier 'org' or 'cod'. returns {name: array N}"""
    base=base or [torch.zeros_like(d[0])]*(N+1); l=avgkl(b.H[N]+base[N],b.H[N]+d[N],q); out={}
    for k in reversed(range(N)):
        l=z0(l)
        if b.amp[k]!=0:
            for n,v in src(k).items(): out.setdefault(n,np.zeros(N))[k]=ip(l,v)
        fn=(lambda y,k=k:b.raw(b.org,k,y)) if carrier=="org" else cod(k); l=l+avgjt(fn,b.H[k]+base[k],b.H[k]+d[k],l,q)
    return out
