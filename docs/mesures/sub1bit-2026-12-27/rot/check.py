"""Numerical check on one group (default: MLP of block 10, k = 21), rounding 3 bits, clean and displaced stream, on TRAIN covariance windows and on validation windows. usage: check.py kind k"""
from rot import *
import rot
k0=int(sys.argv[3]); X=windows("train")[NF+NS:]; O=[]
def reads(h):
    """eps on the clean stream and eps' on the damaged one, both divided by |h|"""
    d=torch.zeros_like(h)
    for k in range(k0+1):
        c=Coded(k,kind); g=run(k,h)
        if k==k0:
            F_=FI[k]; q=h.norm(dim=-1,keepdim=True); a=run(k,h+d); b=c(h+d); e1=b-a-expl(F_,g,a-g,q); F0=dict(F_); F0["Zp"]=None; e0=c(h)-g-expl(F0,g,None,q); return e0/q,e1/q,q,d
        d=d if k==0 else z0(d+c(h+d)-g); h=h+g
cov=lambda x:dbl(flat(x).T@flat(x))/len(flat(x))
for nm,Y in (("train covariance windows (64)",X),("validation windows",windows("validation"))):
    e0,e1,q,d=reads(torch.cat([emb(Y[i:i+BS]) for i in range(0,len(Y),BS)])); C=cov(e1); s=lambda x,y:float((x*y)[:,1:].double().sum())
    crr=lambda a,b:(s(a,b)/s(a,a),s(b,b)/s(a,a),s(a,b)/(s(a,a)*s(b,b))**.5); base_=crr(e0,e1); gram=lambda x:x[0,1:257]@x[0,1:257].T
    for t in ("R1a","R1b","R2a","R3a","R4a"):
        U=lambda x:transform(t,k0,FI[k0],x,torch.ones_like(q)); f1=U(e1); f0=U(e0) if t[:2]!="R4" else e0@torch.linalg.lstsq(flat(e1),flat(f1)).solution   # R4: the same map for both; nn=lambda x:x.norm(dim=-1)[:,1:]
        say(nm,t,"| covariance changed by (Frobenius, relative)",f"{float((cov(f1)-C).norm()/C.norm()):.2e}","| norm token by token, largest relative change",f"{float((nn(f1)/nn(e1)-1).abs().max()):.1e}","| Gram kernel (256 tokens), relative change",f"{float((gram(f1)-gram(e1)).norm()/gram(e1).norm()):.1e}","| c, r2, rho",[round(x,5) for x in base_],"->",[round(x,5) for x in crr(f0,f1)],"| cos with own eps'",round(s(f1,e1)/s(e1,e1),3))
