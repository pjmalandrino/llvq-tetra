"""Law K: lam_K read on the surrogate coder (surr.py), each group alone, train windows, at the stream v3 predicts for the REAL coder; then v3 with lam replaced by lam_K, everything else (Q', nu, S) unchanged. No assembled pass. usage: lawK.py q net kind   (kind: the real coder)"""
import sys; from bench2 import *
exec((SY/"pred.py").read_text().split("def measure")[1].join(["def measure",""]).split("def fit3m")[0])
net,kind=sys.argv[2:4]; setnet(net); P=torch.load(FD/f"v3_{net}_{kind}.pt",map_location=DEV)
def own_stream():
    """the recursion of fit3m with the saved fits and the same draws"""
    setkind(kind); h=b.org.embed_tokens(X); d=torch.zeros_like(h); g3=torch.Generator(device=DEV).manual_seed(31); S_=[]
    for k in range(N):
        g=bat(lambda x:b.raw(b.org,k,x),h); S_.append(d.half().cpu()); G=bat(lambda x:b.raw(b.org,k,x),h+d)-g
        if b.amp[k]==0: d=z0(d+G); h=h+g; continue
        o=P[k]; e0=coder(k)(h)-g; y=d+(G if o["Qp"] is None else G-G@o["Qp"].T)+e0
        if o["Qp"] is not None: y=y+mem(o,e0+g@o["Q"].T-o["b"]*h.norm(dim=-1,keepdim=True),G,g,torch.randn(G.shape,generator=g3,device=DEV),"m")
        d=z0(y); h=h+g
    return S_
S_=own_stream(); setkind(kind+"K"); h=b.org.embed_tokens(X); rows,bins=[],[]; PK=[None]*N
for k in range(N):
    ob=lambda y:bat(lambda x:b.raw(b.org,k,x),y); g=ob(h)
    if b.amp[k]!=0:
        p=fitQ(k,h,g); c=coder(k); e0=c(h)-g; q=h.norm(dim=-1,keepdim=True); eps=e0+g@p["Q"].T-p["b"]*q; ep0=flat(eps/q); xx=ep0.square().sum(-1); g2=flat(g).square().sum(-1); x=S_[k].to(DEV).float()
        if float(x.square().sum())>0:
            _,oo=measure(k,h,g,e0,eps,p,c,ob,x,q,ep0,xx,g2,0,1.,rows,bins,True); PK[k]=oo
            measure(k,h,g,e0,eps,p,c,ob,.5*x,q,ep0,xx,g2,0,.5,rows,bins)
    h=h+g
rows=np.array(rows); R=np.load(SY/f"d/mem_{net}_{kind}.npz")["rows"]; one=lambda r:r[(r[:,1]==0)&(r[:,2]==1)]; A,B_=one(rows),one(R); assert (A[:,0]==B_[:,0]).all(); say("stream check, a of the real coder against here (max abs rel)",float(np.abs(A[:,3]/B_[:,3]-1).max()))
A,B_=A[A[:,0]%2==1],B_[B_[:,0]%2==1]; rk=lambda v:np.argsort(np.argsort(v)); sp=float(np.corrcoef(rk(A[:,5]),rk(B_[:,5]))[0,1]); setkind(kind); P2={k:dict(o) for k,o in P.items()}
for k in P2:
    if PK[k] and k%2==1: P2[k]["lam"]=PK[k]["lam"]
law.gen.manual_seed(3); K=[b.kl(b.H[N]+stream3(P2)[N]) for _ in range(2)]; np.savez(SY/f"d/lawK_{net}_{kind}.npz",K=np.array(K),rows=rows,spearman=sp); m=lambda r,j:[round(float(np.median(r[r[:,0]%2==i,j])),3) for i in (1,)]
say("LAWK",net,kind,"joint",np.round(K,4).tolist(),"| c single groups, real",m(B_,5),"surrogate",m(A,5),"lam-free",m(B_,7),"| Spearman real/surrogate",round(sp,3),"rms",round(float(np.sqrt(((A[:,5]-B_[:,5])**2).mean())),3),"real/lam-free: Spearman",round(float(np.corrcoef(rk(B_[:,7]),rk(B_[:,5]))[0,1]),3),"| lam real",m(B_,10),"surrogate",m(A,10))
