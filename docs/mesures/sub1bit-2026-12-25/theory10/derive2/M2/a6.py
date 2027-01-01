"""Question 3 on the 84 true falls (falls.npz, 4 windows, CPU) and the own curvature (gn_0_2.npz)."""
import numpy as np,os
from a1 import R,L,S,K,sp
f=np.load("falls.npz"); D=f["D"]; ok=~np.isnan(D).any((0,1)); D=D[:,:,ok]; n=D.shape[2]; d,r,l,s=(x[:,:,:n].mean(2) for x in (D,R,L,S)); print(n,"windows")
print("sums: fall %.3f R %.3f L %.3f S1 %.3f KL %.3f ; by kind fall %s R %s S1 %s"%(d.sum(),r.sum(),l.sum(),s.sum(),f["K0"][:n].mean(),d.sum(0).round(3),r.sum(0).round(3),s.sum(0).round(3)))
print("negative falls by kind",(d<0).sum(0),"R<0",(r<0).sum(0),"R-S1<0",(r-s<0).sum(0),"sign agreement of R-S1 with fall",[round(float(((r-s>0)==(d>0))[:,k].mean()),2) for k in range(3)],"of R",[round(float(((r>0)==(d>0))[:,k].mean()),2) for k in range(3)])
def sc(p,t,n,a=0): print("  %-28s sum %.3f rel rms %.2f rank all %.2f in kind %s"%(n,p[a:].sum(),np.sqrt(((p-t)[a:]**2).sum()/(t[a:]**2).sum()),sp(p[a:],t[a:]),[round(float(sp(p[a:,k],t[a:,k])),2) for k in range(3)]))
for a in (0,3):
    print("against the true fall, blocks",a,"to 27")
    for p,nm in ((r,"R"),(r-s,"R - S1 (no fit)"),(s,"S1"),(l,"L"),(l-s,"L - S1 (no fit)")): sc(p,d,nm,a)
c=(s*(r-d)).sum()/(s*s).sum(); print("least squares c in R - D = c S1: %.2f ; by kind %s ; medians (R-D)/S1 by kind %s"%(c,((s*(r-d)).sum(0)/(s*s).sum(0)).round(2),np.median((r-d)/s,0).round(2)))
g=np.random.default_rng(0); q=[]
for _ in range(400):
    p=g.permutation(28); a,b=p[:14],p[14:]; e=lambda P,T:np.sqrt(((P-T)**2).sum()/(T**2).sum()); k1=(r[a]*d[a]).sum()/(r[a]**2).sum(); c1=(s[a]*(r-d)[a]).sum()/(s[a]**2).sum(); X=np.stack([r,s],-1); w=np.linalg.lstsq(X[a].reshape(-1,2),d[a].ravel(),rcond=None)[0]
    q.append((e(k1*r[b],d[b]),e(r[b]-s[b],d[b]),e(r[b]-c1*s[b],d[b]),e(X[b]@w,d[b])))
print("held-out half of the blocks, rel rms (median [5,95]): aR %s ; R-S1 %s ; R-cS1 %s ; aR-cS1 %s"%tuple("%.2f [%.2f,%.2f]"%(np.median(x),*np.percentile(x,[5,95])) for x in np.array(q).T))
if os.path.exists("gn_0_2.npz"):
    O=np.load("gn_0_2.npz")["O"]; m=O.shape[2]; O=O.mean(2); d,r,s=(x[:,:,:m].mean(2) for x in (D,R,S)); sl,cu,gn=O[...,0],O[...,1],O[...,2]
    print("own curvature on",m,"windows: slope by differences against R rel rms %.3f; sums: R %.3f fall %.3f half total %.3f half GN %.3f half NL %.3f S1 %.3f"%(np.sqrt(((sl-r)**2).sum()/(r**2).sum()),r.sum(),d.sum(),cu.sum()/2,gn.sum()/2,(cu-gn).sum()/2,s.sum())); print("by kind: R-D",(r-d).sum(0).round(3),"half GN",(gn.sum(0)/2).round(3),"half NL",((cu-gn).sum(0)/2).round(3),"S1",s.sum(0).round(3))
    for a in (0,3):
        print("blocks",a,"to 27")
        for p,nm in ((r,"R"),(r-gn/2,"R - GN/2"),(r-cu/2,"R - (GN+NL)/2"),(r-s,"R - S1")): sc(p,d,nm,a)
    print("signs by kind: R-GN/2",[round(float(((r-gn/2>0)==(d>0))[:,k].mean()),2) for k in range(3)],"R-(GN+NL)/2",[round(float(((r-cu/2>0)==(d>0))[:,k].mean()),2) for k in range(3)]); print("rank GN/2 vs S1 in kind",[round(float(sp(gn[:,k],s[:,k])),2) for k in range(3)])
    for b,k in ((5,0),(12,1),(20,2),(9,0)): print("  block",b,K[k],"R %.5f fall %.5f GN/2 %.5f NL/2 %.5f S1 %.5f"%(r[b,k],d[b,k],gn[b,k]/2,(cu-gn)[b,k]/2,s[b,k]))
