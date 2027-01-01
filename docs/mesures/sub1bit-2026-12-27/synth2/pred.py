"""Single groups only, NO assembled pass. usage: pred.py q T|R kinds [savecommon]
For each arm: singles S', law v1 (law.py PN, unchanged), law v3 (two draws), and the memory of every coded group alone, train windows, at
 own displacement x (.25,.5,1,2,4) (the error the law itself predicts), at a common displacement (the law's stream of the first arm run with savecommon, x .5, 1) and at an isotropic Gaussian one with the common one's norm, position by position.
Output d/pred_<net>_<kind>.npz (S', K0, v1, v3) and d/mem_<net>_<kind>.npz (rows, bins); fits in w/fits."""
import sys; from bench2 import *
import law
net=sys.argv[2]; kinds=sys.argv[3].split(","); SAVE=len(sys.argv)>4; COM=SY/f"w/common_{net}.pt"
COL="k disp scale a_med a_w c c_held c_null ratio ratio_null lam nu r2 c_staticQ dh".split()
def measure(k,h,g,e0,eps,p,c,ob,x,q,ep0,xx,g2,disp,scale,rows,bins,want=False):
    G=ob(h+x)-g; r=c(h+x)-g-G-e0; u,v=flat(G/q),flat(r/q); Z,res,r2=ridge(u,v); ep1=flat((eps+r-G@Z.T)/q); a=flat(G).square().sum(-1)/g2; xy=(ep0*ep1).sum(-1); yy=ep1.square().sum(-1); rho=(flat(g)*flat(G)).sum(-1)/g2
    E=[float((yy-2*xy/(1+l*a)+xx/(1+l*a)**2).sum()) for l in LG]; i=int(np.argmin(E)); nu=float(((yy-xx)*(xx*a)).sum()/(xx*a).square().sum()); X_=float(xx.sum()); hd=slice(len(xx)*3//4,None)
    epQ=flat((eps+r+G@p["Q"].T)/q); rows.append([k,disp,scale,float(a.median()),float((a*xx).sum())/X_,float(xy.sum())/X_,float(xy[hd].sum()/xx[hd].sum()),float((xx*(1+rho)).sum())/X_,float(yy.sum())/X_,float((xx*(1+2*rho+a)).sum())/X_,LG[i],nu,r2,float((ep0*epQ).sum())/X_,float((x.square().sum(-1)/h.square().sum(-1))[:,1:].median())])
    o=a.argsort(); 
    for c_ in o.chunk(10): s=float(xx[c_].sum()); bins.append([k,disp,scale,float((a*xx)[c_].sum())/s,float(xy[c_].sum())/s,float(yy[c_].sum())/s,float((xx*(1+rho))[c_].sum())/s])
    if want: return G,dict(Qp=-Z,lam=LG[i],nu=nu,r2=r2,ratio=float(yy.sum())/X_,c=float(xy.sum())/X_,a=float(a.median()))
def fit3m(com):
    """v3.fit3, same arithmetic and same draws, with the extra displacements read on the way"""
    h=b.org.embed_tokens(X); d=torch.zeros_like(h); out={}; g3=torch.Generator(device=DEV).manual_seed(31); gi=torch.Generator(device=DEV).manual_seed(32); rows,bins,keep=[],[],[]
    for k in range(N):
        ob=lambda y:bat(lambda x:b.raw(b.org,k,x),y); g=ob(h)
        if SAVE: keep.append(d.half().cpu())
        if b.amp[k]==0: d=z0(d+ob(h+d)-g); h=h+g; continue
        p=fitQ(k,h,g); c=coder(k); e0=c(h)-g; q=h.norm(dim=-1,keepdim=True); eps=e0+g@p["Q"].T-p["b"]*q; o=dict(Q=p["Q"],b=p["b"],L=p["L"]/p["kapM"]**.5,Qp=None,kapM=p["kapM"],r2s=p["r2"],e2=p["e2"]); ep0=flat(eps/q); xx=ep0.square().sum(-1); g2=flat(g).square().sum(-1); A=(k,h,g,e0,eps,p,c,ob)
        if float(d.square().sum())>0:
            G,oo=measure(*A,d,q,ep0,xx,g2,0,1.,rows,bins,True); o.update(oo)
            for s in (.25,.5,2.,4.): measure(*A,s*d,q,ep0,xx,g2,0,s,rows,bins)
        else: G=torch.zeros_like(g)
        if com is not None and k>1:
            y=com[k].to(DEV).float()
            for s in (.5,1.): measure(*A,s*y,q,ep0,xx,g2,1,s,rows,bins)
            z=torch.randn(y.shape,generator=gi,device=DEV); measure(*A,z0(z*(y.norm(dim=-1,keepdim=True)/z.norm(dim=-1,keepdim=True))),q,ep0,xx,g2,2,1.,rows,bins)
        out[k]=o; y=d+(G if o["Qp"] is None else G-G@o["Qp"].T)+e0
        if o["Qp"] is not None: y=y+mem(o,eps,G,g,torch.randn(G.shape,generator=g3,device=DEV),"m")
        d=z0(y); h=h+g
    if SAVE: torch.save(torch.stack(keep),COM)
    return out,np.array(rows),np.array(bins)
setnet(net)
for i,kind in enumerate(kinds):
    s=setkind(kind)
    if s is None: s=np.array([0.]+[b.single(k,1.) for k in range(1,N)])
    say(net,kind,"S'",round(s.sum(),4),"largest single",round(s.max(),4),"group",int(s.argmax()))
    law.MO[:]=["K0","PN"]; law.gen.manual_seed(3); law.arm=lambda *a_,**k_:s; _,r1,geo_=law.predict(kind); say("v1",r1)
    com=torch.load(COM) if COM.exists() and not SAVE else None; P,rows,bins=fit3m(com); K3=[b.kl(b.H[N]+stream3(P)[N]) for _ in range(2)]; torch.save(P,FD/f"v3_{net}_{kind}.pt")
    np.savez(SY/f"d/pred_{net}_{kind}.npz",S=s.sum(),s=s,K0=r1["K0"],v1=r1["PN"],v3=np.array(K3),geo=geo_,J=b.J); np.savez(SY/f"d/mem_{net}_{kind}.npz",cols=np.array(COL),rows=rows,bins=bins)
    own=rows[(rows[:,1]==0)&(rows[:,2]==1)]; me=lambda j,z:round(float(np.median(own[own[:,0]%2==z,j])),3)
    say("PRED",net,kind,"S'",round(s.sum(),4),"K0",round(r1["K0"],4),"v1",round(r1["PN"],4),"v3",np.round(K3,4).tolist(),"J",round(b.J,3),"| own displacement, medians attn, mlp:",{n:(me(COL.index(n),0),me(COL.index(n),1)) for n in ("a_med","c","c_held","c_null","ratio","ratio_null","lam","r2")},"static r2",round(float(np.median([P[k]["r2s"] for k in P])),3),"e2",round(float(np.median([P[k]["e2"] for k in P])),4))
    SAVE=False
