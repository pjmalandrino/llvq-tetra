"""Pattern statistics alone: logits z ~ N(0,s^2), z' of std s' and correlation rho with z. formula c = exp(rho s s' - s^2), r2 = exp(s'^2 - s^2)."""
from common import *
n=1024; R=400
for s,s1,rho,nm in ((1,1,.8,"replaced"),(1,1.2,1/1.2,"added, var .44"),(1.5,1.5,.8,"replaced"),(1.5,1.7,1.5/1.7,"added, var .64"),(1.5,1.2,.9,"flattened"),(2.5,2.5,.8,"replaced, beyond s^2=ln n/2"),(2.5,2.8,2.5/2.8,"added, beyond")):
    z=torch.randn(R,n); y=rho*z+(1-rho**2)**.5*torch.randn(R,n); A,A1=(s*z).softmax(-1),(s1*y).softmax(-1); q=float(A.square().sum()); print(nm,s,s1,round(rho,3),"measured c",round(float((A*A1).sum())/q,3),"r2",round(float(A1.square().sum())/q,3),"| formula",round(math.exp(rho*s*s1-s*s),3),round(math.exp(s1*s1-s*s),3))
