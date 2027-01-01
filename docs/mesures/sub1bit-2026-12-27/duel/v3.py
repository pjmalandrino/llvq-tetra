"""LAW V3 (memory law). The unexplained part of a coded group's error is REPLACED along the stream, not added to.
d_(k+1) = d_k + G + f - Q'G + (c-1) eps + sqrt(1 + nu a - c^2) |eps| z,   a = |G|^2/|g|^2 at the position, c = 1/(1 + lam a), z ~ N(0, S/tr S).
eps = f + Q g - b |h| the static residual (v1). Measured on each coded group ALONE, train windows, displaced by the error the law itself predicts: Q' (as v2), lam (memory), nu (energy drift of the residual).
Modes: 'm' memory + fresh (the law); 'f' forgetting only; '0' neither = v2 on its own probe.  usage: v3.py q|p kinds"""
import sys; from v2 import *
LG=[0]+np.geomspace(.02,50,24).tolist()
def fit3(kind,save=False):
    fn=FD/f"v3_{w}_{kind}.pt"
    if fn.exists(): return torch.load(fn,map_location=DEV)
    h=b.org.embed_tokens(X); d=torch.zeros_like(h); out={}; g3=torch.Generator(device=DEV).manual_seed(31)
    for k in range(N):
        ob=lambda y:bat(lambda x:b.raw(b.org,k,x),y); g=ob(h)
        if b.amp[k]==0: d=z0(d+ob(h+d)-g); h=h+g; continue
        p=fitQ(k,h,g); c=coder(k); e0=c(h)-g; q=h.norm(dim=-1,keepdim=True); eps=e0+g@p["Q"].T-p["b"]*q; G=ob(h+d)-g; o=dict(Q=p["Q"],b=p["b"],L=p["L"]/p["kapM"]**.5,Qp=None)
        if float(z0(G).square().sum())>0:
            r=c(h+d)-g-G-e0; u,v=flat(G/q),flat(r/q); Z,res,r2=ridge(u,v); ep1=flat((eps+r-G@Z.T)/q); ep0=flat(eps/q); a=flat(G).square().sum(-1)/flat(g).square().sum(-1); xy=(ep0*ep1).sum(-1); xx=ep0.square().sum(-1); yy=ep1.square().sum(-1)
            E=[float((yy-2*xy/(1+l*a)+xx/(1+l*a)**2).sum()) for l in LG]; i=int(np.argmin(E)); nu=float(((yy-xx)*(xx*a)).sum()/(xx*a).square().sum())
            o.update(Qp=-Z,lam=LG[i],nu=nu,r2=r2,ratio=float(yy.sum()/xx.sum()),c=float(xy.sum()/xx.sum()),a=float(a.median()))
        out[k]=o; h_=G if o["Qp"] is None else G-G@o["Qp"].T
        y=d+h_+e0
        if o["Qp"] is not None: y=y+mem(o,eps,G,g,torch.randn(G.shape,generator=g3,device=DEV),"m")
        d=z0(y); h=h+g
    if save: torch.save(out,fn)
    return out
def mem(o,eps,G,g,z,mode):
    a=G.square().sum(-1,keepdim=True)/g.square().sum(-1,keepdim=True); c=1/(1+o["lam"]*a); y=(c-1)*eps
    return y if mode=="f" else y+((1+o["nu"]*a-c*c).clamp_min(0)).sqrt()*eps.norm(dim=-1,keepdim=True)*(z@o["L"].T)
def step3(k,x,P,on=True,mode="m",z=None):
    H=b.H[k]; g=b.H[k+1]-H; G=b.raw(b.org,k,H+x)-g; y=x+G
    if on and b.amp[k]!=0:
        o=P[k]; y=y+fr(k)
        if o["Qp"] is not None:
            y=y-G@o["Qp"].T
            if mode!="0": y=y+mem(o,fr(k)+g@o["Q"].T-o["b"]*H.norm(dim=-1,keepdim=True),G,g,rnd(G.shape) if z is None else z,mode)
    return z0(y)
def stream3(P,mode="m"):
    d=[torch.zeros_like(b.H[0])]
    for k in range(N): d.append(step3(k,d[-1],P,True,mode))
    return d
if __name__=="__main__":
    J=np.load(RUN/f"theory7b/resp/jt_{w}.npz")
    for kind in (KD if sys.argv[2]=="all" else sys.argv[2].split(",")):
        arm(b,kind); P=fit3(kind); ref=float(J[kind+"_all"]); r={m:round(b.kl(b.H[N]+stream3(P,m)[N])/ref,3) for m in ("m","f","0")}; med=lambda n,i:round(float(np.median([P[k][n] for k in P if P[k]["Qp"] is not None and k%2==i])),3)
        say(w,kind,"measured",round(ref,3),"| pred/meas",r,"| medians attn, mlp:",{n:(med(n,0),med(n,1)) for n in ("ratio","c","lam","nu","a","r2")})
