"""Question 4, fitted rivals on the saved arrays: fit on half the blocks (or windows), score on the rest. A score = 1 - sum(R-p)^2/sum(R-kind mean)^2 is not used: we give relative rms sqrt(sum(p-R)^2/sum R^2) and rank in kind."""
import numpy as np
from a1 import R,L,S,sp,KP,KH
g=np.random.default_rng(1); G=lambda X,b,w: X[b][:,:,w].mean(2)
def models(l,r,s,l2,s2,n1,n2):
    yield "L as is",l2
    yield "one scale",l2*(l*r).sum()/(l*l).sum()
    yield "scale a kind",l2*(l*r).sum(0)/(l*l).sum(0)
    def ls(f1,f2):
        c=np.linalg.lstsq(f1.reshape(-1,f1.shape[-1]),r.ravel(),rcond=None)[0]; return f2@c
    yield "a L + b S1",ls(np.stack([l,s],-1),np.stack([l2,s2],-1))
    yield "a S1 (no Lost Response)",ls(s[...,None],s2[...,None])
    d1,d2=n1[:,None]*np.ones((1,3)),n2[:,None]*np.ones((1,3)); yield "scale with depth trend",ls(np.stack([l,l*d1/27],-1),np.stack([l2,l2*d2/27],-1))
def go(split,name,no0=False):
    acc={}
    for _ in range(400):
        if split=="blocks": p=g.permutation(np.arange(1 if no0 else 0,28)); a,b=np.sort(p[:14]),np.sort(p[14:]); wa=wb=np.arange(16)
        else: p=g.permutation(16); a=b=np.arange(1 if no0 else 0,28); wa,wb=p[:8],p[8:]
        r2=G(R,b,wb)
        for n,q in models(G(L,a,wa),G(R,a,wa),G(S,a,wa),G(L,b,wb),G(S,b,wb),a,b): acc.setdefault(n,[]).append((np.sqrt(((q-r2)**2).sum()/(r2**2).sum()),q.sum()/r2.sum(),*[sp(q[:,k],r2[:,k]) for k in range(3)]))
    print(name)
    for n,v in acc.items(): v=np.array(v); print("  %-26s rel rms %.2f [%.2f, %.2f] sum/R %.2f rank in kind %s"%(n,np.median(v[:,0]),*np.percentile(v[:,0],[5,95]),np.median(v[:,1]),np.round(np.nanmedian(v[:,2:],0),2)))
go("blocks","fit on 14 blocks, score on 14"); go("windows","fit on 8 windows, score on 8 (same groups)"); go("blocks","blocks, block 0 left out of both",True)
c=[]
for _ in range(400): p=g.permutation(16); c.append(np.abs(KP[p[8:]].mean()*KH[p[:8]].sum()/KP[p[:8]].sum()/KH[p[8:]].mean()-1))
print("KL level, one scale fitted on 8 windows, error on 8: median %.3f (window transfer only, one recipe: says nothing on another)"%np.median(c))
