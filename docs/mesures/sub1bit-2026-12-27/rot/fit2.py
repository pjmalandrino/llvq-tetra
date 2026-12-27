"""Maps and residual covariance of every group on TRAIN windows, on the plain assembled coded stream. usage: fit.py kind [last group: timing only]. Saves fit/<kind>.pt
Windows: NF+NS=24 for the maps (20 fit, 4 choose the ridge), NC=64 others for the covariance."""
from base2 import *
kind=sys.argv[1]; LAST=int(sys.argv[2]) if len(sys.argv)>2 else 999; OUT=S/f"fit/{w+chr(95) if w!=chr(113) else str()}{kind}.pt"
if OUT.exists(): raise SystemExit("exists")
n1=NF*(T-1); RID=(1e-5,1e-4,1e-3,1e-2,1e-1,1.)
def ridge(u,v,center):
    mu,mv=(u.mean(0),v.mean(0)) if center else (0.,0.); u,v=u-mu,v-mv; A=dbl(u[:n1].T@u[:n1]); C=dbl(v[:n1].T@u[:n1]); ev,U=torch.linalg.eigh(A); BU=C@U; best=None
    for r in RID:
        Z=((BU/(ev.clamp_min(0)+r*ev.mean()))@U.T).float().to(DEV); E=float((v[n1:]-u[n1:]@Z.T).square().sum())
        if best is None or E<best[0]: best=(E,Z,r)
    return best[1],mu,mv,1-best[0]/float(v[n1:].square().sum())
X=windows("train"); h=torch.cat([emb(X[i:i+BS]) for i in range(0,len(X),BS)]); d=torch.zeros_like(h); FT=slice(0,NF+NS); CV=slice(NF+NS,None); O={}; t0=time.time()
for k in range(min(N,LAST+1)):
    c=Coded(k,kind); g=run(k,h); q=h.norm(dim=-1,keepdim=True)
    if k==0: h=h+g; continue
    a=run(k,h+d) if k>1 else g; b=c(h+d); G=a-g; E=(b-a)/q; e0=(c(h)-g)/q if k>1 else E
    Z,mu,mv,R0=ridge(flat((g/q)[FT]),flat(e0[FT]),True); Zp,R1=None,0.
    if k>1: Zp,_,_,R1=ridge(flat((G/q)[FT]),flat((E-e0)[FT]),False)
    F_=dict(Z=Z,mu=mu,mv=mv,Zp=Zp); ep=flat(((b-a)-expl(F_,g,G,q))[CV]/q[CV]); C=dbl(ep.T@ep)/len(ep); ev,V=torch.linalg.eigh((C+C.T)/2)
    F_.update(V=V.float(),ev=ev.float(),R0=R0,R1=R1,share=float(ep.square().sum()/flat(E[CV]).square().sum())); O[k]={x:(y.cpu() if torch.is_tensor(y) else y) for x,y in F_.items()}
    d=z0(d+b-g); h=h+g
    if k%8==1 or LAST<999: say("group",k,"R2 static",round(R0,3),"response",round(R1,3),"residual share of the error energy",round(F_["share"],3),"eff. rank",round(float(ev.sum()**2/ev.square().sum()),1))
if LAST==999: torch.save(O,str(OUT)+".tmp"); os.replace(str(OUT)+".tmp",OUT)
say("DONE fit",kind,round(time.time()-t0),"s")
