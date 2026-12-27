"""Joint KL with the residual of MLP groups replaced: zero, e, -e, R1 e, -R1 e, R2 e, -R2 e. Attention groups stay plainly coded, stream recomputed downstream. usage: W=q|s rote.py kind transforms sites
transforms: 0 +R0 -R0 +R1a -R1a ... (umat and its seeds copied from rot.py). sites: mlp (all MLP groups) and/or block numbers (that MLP alone, extra), comma-separated. "gate" as the only transform: +R0 on mlp against the plain assembly.
Saves e/<model>_<kind>_<site>_<transform>.npy (KL by window), resumable."""
from base2 import *
import subprocess
kind,TR,SI=sys.argv[1],sys.argv[2].split(","),sys.argv[3].split(","); GATE=TR==["gate"]; TR=["+R0"] if GATE else TR; LAST=int(os.environ.get("LAST","999"))
if not GATE: assert subprocess.run(["shasum","-a","256","-c","PREDICT.sha256"],cwd=S,capture_output=True).returncode==0,"PREDICT.sha256 missing or wrong"
SD={x:i for i,x in enumerate("abcdefgh")}; FI=torch.load(S/f"fit/{'' if w=='q' else w+'_'}{kind}.pt",mmap=True); X=windows("validation"); t0=time.time(); H=emb(X); dP=torch.zeros_like(H); dd={}
def umat(t,k,F_):
    g=torch.Generator().manual_seed(100000*(1+"R1 R2".split().index(t[:2]))+1000*SD[t[2]]+k)
    if t[:2]=="R1": s=(torch.randint(0,2,(D,),generator=g)*2-1).float().to(DEV); V=F_["V"]; return (V*s)@V.T
    A,Rr=torch.linalg.qr(torch.randn(D,D,generator=g,dtype=torch.float64)); return (A*torch.sign(torch.diagonal(Rr))).float().to(DEV)
def transform(t,k,F_,ep):
    if t=="0": return torch.zeros_like(ep)
    s=1. if t[0]=="+" else -1.
    return s*ep if t[1:]=="R0" else s*(ep@umat(t[1:],k,F_).T)
WANT=[(s,t) for s in SI for t in TR if GATE or not (S/f"e/{w}_{kind}_{s}_{t}.npy").exists()]
for k in range(min(N,LAST+1)):
    c=Coded(k,kind); g=run(k,H); q=H.norm(dim=-1,keepdim=True)
    if k==0: H=H+g; continue
    F_={x:(y.to(DEV) if torch.is_tensor(y) else y) for x,y in FI[k].items()}; new=[u for u in WANT if u not in dd and k%2 and (u[0]=="mlp" or int(u[0])==k//2)]; bP=c(H+dP); eP=None
    if new:                                                                                   # streams that leave the plain assembly here: same input, one residual
        a=run(k,H+dP) if k>1 else g; ex=expl(F_,g,a-g,q); eP=bP-a-ex
        for u in new: dd[u]=z0(dP+a+ex+transform(u[1],k,F_,eP)-g)
    for u in [v for v in dd if v not in new]:
        x=H+dd[u]; b=c(x)
        if u[0]=="mlp" and k%2: a=run(k,x); ex=expl(F_,g,a-g,q); b=a+ex+transform(u[1],k,F_,b-a-ex)
        dd[u]=z0(dd[u]+b-g)
    dP=z0(dP+bP-g); H=H+g
    if k%16==1: say("group",k,"streams",len(dd))
lp=logp(fin(H)); K={u:kl(lp,H+x) for u,x in dd.items()}; pl=kl(lp,H+dP)
if LAST==999: np.save(S/f"e/{w}_{kind}_plain.npy",pl)
say(w,kind,"plain",round(float(pl.mean()),7),pl.round(4).tolist())
for (s,t),v in K.items():
    if GATE: say("GATE",w,kind,s,"identity over plain",f"{float(v.mean()/pl.mean()-1):.2e}"); continue
    if LAST==999: np.save(S/f"e/{w}_{kind}_{s}_{t}.npy",v)
    say(w,kind,s,t,round(float(v.mean()),6),v.round(4).tolist())
say("DONE",round(time.time()-t0),"s")
