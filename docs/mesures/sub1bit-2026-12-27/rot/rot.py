"""Joint KL with the residual of every coded group transformed, group after group, stream recomputed. usage: rot.py kind transforms [where: all att mlp]   transforms: R0 R1a R1b R2a R2b R3a R3b, extra R4a R4b
Saves d/<kind>_<transform>_<where>.npy (KL by window), one file each, resumable. R1, R2, R3 refuse to run unless PREDICT-R.md is hashed."""
from base import *
import subprocess
kind,TR,WH=sys.argv[1],sys.argv[2].split(","),sys.argv[3] if len(sys.argv)>3 else "all"; LAST=int(os.environ.get("LAST","999"))
if any(t[:2]!="R0" for t in TR): assert subprocess.run(["shasum","-a","256","-c","PREDICT.sha256"],cwd=S,capture_output=True).returncode==0,"PREDICT.sha256 missing or wrong"
TR=[t for t in TR if not (S/f"d/{kind}_{t}_{WH}.npy").exists()]; FI=torch.load(S/f"fit/{kind}.pt",mmap=True); X=windows("validation"); t0=time.time()
H=emb(X); dP=torch.zeros_like(H); dd={t:torch.zeros_like(H) for t in TR}; SD={"a":0,"b":1}
def umat(t,k,F_):
    g=torch.Generator().manual_seed(100000*(1+"R1 R2".split().index(t[:2]))+1000*SD[t[2]]+k)
    if t[:2]=="R1": s=(torch.randint(0,2,(D,),generator=g)*2-1).float().to(DEV); V=F_["V"]; return (V*s)@V.T
    A,Rr=torch.linalg.qr(torch.randn(D,D,generator=g,dtype=torch.float64)); return (A*torch.sign(torch.diagonal(Rr))).float().to(DEV)
def transform(t,k,F_,ep,q):
    if t[:2]=="R0": return ep
    if t[:2]=="R4":                                                                                                      # EXTRA: as R1, in the eigenbasis of eps/|h| on the windows READ, in the run in progress: keeps their covariance exactly
        u=flat(ep/q); C=dbl(u.T@u); V=torch.linalg.eigh((C+C.T)/2)[1].float().to(DEV); g=torch.Generator().manual_seed(400000+1000*SD[t[2]]+k); return ep@((V*(torch.randint(0,2,(D,),generator=g)*2-1).float().to(DEV))@V.T).T
    if t[:2] in ("R1","R2"): return ep@umat(t,k,F_).T
    g=torch.Generator().manual_seed(300000+1000*SD[t[2]]+k); u=ep/q; o=torch.zeros_like(ep)                              # R3: direction of another token of the window, this token's own |eps|
    for i in range(len(ep)): o[i,1:]=u[i,1:][torch.randperm(T-1,generator=g).to(DEV)]
    return o*(ep.norm(dim=-1,keepdim=True)/o.norm(dim=-1,keepdim=True).clamp_min(1e-12))
if __name__=="__main__":
    PL="R0" in TR
    for k in range(min(N,LAST+1)):
        c=Coded(k,kind); g=run(k,H); q=H.norm(dim=-1,keepdim=True)
        if k==0: H=H+g; continue
        F_={x:(y.to(DEV) if torch.is_tensor(y) else y) for x,y in FI[k].items()}; on=WH=="all" or (WH=="att")==(k%2==0)
        if PL: dP=z0(dP+c(H+dP)-g)                                                                                       # the plain assembly, for the gate
        for t in TR:
            x=H+dd[t]; b=c(x)
            if on: a=run(k,x) if k>1 else g; ex=expl(F_,g,a-g,q); b=a+ex+transform(t,k,F_,b-a-ex,q)
            dd[t]=z0(dd[t]+b-g)
        H=H+g
        if k%8==1: say("group",k)
    lp=logp(fin(H)); K={t:kl(lp,H+x) for t,x in dd.items()}
    if PL: K["plain"]=kl(lp,H+dP)
    for t,v in K.items():
        if LAST==999: np.save(S/f"d/{kind}_{t}_{WH}.npy",v)
        say(kind,t,WH,round(float(v.mean()),6),v.round(4).tolist())
    say("DONE rot",kind,TR,WH,round(time.time()-t0),"s")
