"""Why does R1 change the covariance on validation? One group. usage: diag.py r3 R0 21"""
from rot import *
k0=int(sys.argv[3]); X=torch.cat([windows("train")[NF+NS:],windows("validation")]); h=torch.cat([emb(X[i:i+BS]) for i in range(0,len(X),BS)]); d=torch.zeros_like(h)
for k in range(k0+1):
    c=Coded(k,kind); g=run(k,h)
    if k in (5,20,k0):
        F_=FI[k]; q=h.norm(dim=-1,keepdim=True); a=run(k,h+d); b=c(h+d); e=(b-a-expl(F_,g,a-g,q))/q; cov=lambda x:dbl(flat(x).T@flat(x))/len(flat(x)); T_,V_=e[:16],e[16:]; Ct,Cv=cov(T_),cov(V_); r=lambda A,B:round(float((A-B).norm()/B.norm()),3)
        s=lambda C:torch.linalg.eigvalsh(C).flip(0); en=flat(V_).square().sum(-1); et=flat(T_).square().sum(-1)
        say("group",k,"cov val vs train",r(Cv,Ct),"| train half vs half",r(cov(T_[:8]),cov(T_[8:])),"| trace val/train",round(float(Cv.trace()/Ct.trace()),3),"| top eigenvalue shares train",(s(Ct)[:5]/Ct.trace()).numpy().round(3).tolist(),"val",(s(Cv)[:5]/Cv.trace()).numpy().round(3).tolist(),"| share of energy in top 1 % tokens train, val",round(float(et.topk(len(et)//100)[0].sum()/et.sum()),3),round(float(en.topk(len(en)//100)[0].sum()/en.sum()),3))
        for i in range(16,24): print("   val window",i-16,"cov vs train",r(cov(e[i:i+1]),Ct),end=";")
        for i in range(0,4): print("   train window",i,r(cov(e[i:i+1]),Ct),end=";")
        U,Sv=torch.linalg.eigh(Cv); top=Sv[:,-1]; p=(flat(V_)@top.float()).square(); print("\n   val top direction: share of its energy in its top 1 % tokens",round(float(p.topk(len(p)//100)[0].sum()/p.sum()),3),"largest coordinates",top.abs().topk(3))
    d=d if k==0 else z0(d+c(h+d)-g); h=h+g
