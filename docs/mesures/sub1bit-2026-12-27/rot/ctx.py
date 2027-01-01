"""Part F: what the MLP residual offsets. usage: W=q ctx.py kind [gate]
context: attention coded or not, explained part of the MLPs kept or not. B0 no no, B1 yes no, B2 no yes, B3 yes yes. Block 0's attention original always.
feeding of e: rec (recomputed on the stream seen in that run), clean (frozen at eps(h), clean stream), true (frozen at the residual of the plain assembled run). tag: B<i>_<feeding>_<sign><scale>; B<i>_0: no residual.
Saves f/<kind>_<tag>.npy, KL by window, resumable as a whole."""
from base2 import *
import subprocess
kind=sys.argv[1]; GATE=len(sys.argv)>2; assert w=="q"
if not GATE: assert subprocess.run(["shasum","-a","256","-c","PREDICT.sha256"],cwd=S,capture_output=True).returncode==0,"PREDICT.sha256 missing or wrong"
ST=[(3,"rec",1.),(3,"true",1.)] if GATE else [(b,"0",0.) for b in (1,2,3)]+[(b,f,s) for b in range(4) for f in ("rec","clean","true") for s in (1.,-1.)]+[(3,f,s) for f in ("rec","clean","true") for s in (.5,-.5)]
if not GATE and all((S/f"f/{kind}_B{b}_{f}_{s:+g}.npy").exists() for b,f,s in ST): raise SystemExit("done already")
FI=torch.load(S/f"fit/{kind}.pt",mmap=True); X=windows("validation"); t0=time.time(); H=emb(X); dP=torch.zeros_like(H); dd={u:torch.zeros_like(H) for u in ST}; EN=[]
for k in range(N):
    c=Coded(k,kind); g=run(k,H); q=H.norm(dim=-1,keepdim=True)
    if k==0: H=H+g; continue
    F_={x:(y.to(DEV) if torch.is_tensor(y) else y) for x,y in FI[k].items()}; bP=c(H+dP)
    if k%2:
        aP=run(k,H+dP) if k>1 else g; eT=bP-aP-expl(F_,g,aP-g,q); eC=c(H)-g-expl({**F_,"Zp":None},g,None,q); n=lambda x,y:float((x*y/q.square())[:,1:].double().sum()); EN.append((k,n(eC,eC),n(eT,eT),n(eC,eT)))
    for u in ST:
        b,f,s=u; x=H+dd[u]
        if k%2==0: y=c(x) if b in (1,3) else run(k,x)
        else:
            a=run(k,x); ex=expl(F_,g,a-g,q) if (b>=2 or f=="rec") else None; y=a+ex if b>=2 else a
            if s: y=y+s*(eC if f=="clean" else eT if f=="true" else c(x)-a-ex)
        dd[u]=z0(dd[u]+y-g)
    dP=z0(dP+bP-g); H=H+g
    if k%16==1: say("group",k,"streams",len(dd))
lp=logp(fin(H)); pl=kl(lp,H+dP); say(kind,"plain",round(float(pl.mean()),7))
for (b,f,s),x in dd.items():
    v=kl(lp,H+x)
    if GATE: say("GATE",kind,b,f,s,"over plain",f"{float(v.mean()/pl.mean()-1):.2e}"); continue
    np.save(S/f"f/{kind}_B{b}_{f}_{s:+g}.npy",v); say(kind,f"B{b}",f,f"{s:+g}",round(float(v.mean()),6),v.round(4).tolist())
if not GATE: np.save(S/f"f/{kind}_plain.npy",pl); np.save(S/f"f/{kind}_energy.npy",np.array(EN)); E_=np.array(EN); say("MLP residual, frozen clean against true: r2",round(float(np.median(E_[:,2]/E_[:,1])),3),"c",round(float(np.median(E_[:,3]/E_[:,1])),3))
say("DONE",round(time.time()-t0),"s")
