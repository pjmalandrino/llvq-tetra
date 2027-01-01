"""pred.py's measure(), verbatim, as a module."""
from bench4 import *
def measure(k,h,g,e0,eps,p,c,ob,x,q,ep0,xx,g2,disp,scale,rows,bins,want=False):
    G=ob(h+x)-g; r=c(h+x)-g-G-e0; u,v=flat(G/q),flat(r/q); Z,res,r2=ridge(u,v); ep1=flat((eps+r-G@Z.T)/q); a=flat(G).square().sum(-1)/g2; xy=(ep0*ep1).sum(-1); yy=ep1.square().sum(-1); rho=(flat(g)*flat(G)).sum(-1)/g2
    E=[float((yy-2*xy/(1+l*a)+xx/(1+l*a)**2).sum()) for l in LG]; i=int(np.argmin(E)); nu=float(((yy-xx)*(xx*a)).sum()/(xx*a).square().sum()); X_=float(xx.sum()); hd=slice(len(xx)*3//4,None)
    epQ=flat((eps+r+G@p["Q"].T)/q); rows.append([k,disp,scale,float(a.median()),float((a*xx).sum())/X_,float(xy.sum())/X_,float(xy[hd].sum()/xx[hd].sum()),float((xx*(1+rho)).sum())/X_,float(yy.sum())/X_,float((xx*(1+2*rho+a)).sum())/X_,LG[i],nu,r2,float((ep0*epQ).sum())/X_,float((x.square().sum(-1)/h.square().sum(-1))[:,1:].median())])
    o=a.argsort(); 
    for c_ in o.chunk(10): s=float(xx[c_].sum()); bins.append([k,disp,scale,float((a*xx)[c_].sum())/s,float(xy[c_].sum())/s,float(yy[c_].sum())/s,float((xx*(1+rho))[c_].sum())/s])
    if want: return G,dict(Qp=-Z,lam=LG[i],nu=nu,r2=r2,ratio=float(yy.sum())/X_,c=float(xy.sum())/X_,a=float(a.median()))
