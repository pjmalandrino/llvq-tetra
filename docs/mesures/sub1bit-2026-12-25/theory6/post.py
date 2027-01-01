"""Predictions G, I, J from fin_*.npz. usage: post.py w transplant A B | readout A (B) | pyth A B"""
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory5")
from an import *
w,job=sys.argv[1:3]; nms=sys.argv[3:]; Z=np.load(f"fin_{w}.npz"); m=start(w); E=m.embed_tokens.weight.data; lu=unigram(w,len(E)); f=torch.from_numpy(Z["f"]).float(); y=torch.from_numpy(Z["y"]); wi=torch.from_numpy(Z["w"]); G={k:torch.from_numpy(np.load(f"fin_{w}_{k}.npz")["g"]).float() for k in nms}
def split(g,ix): s=state(f[ix],g[ix],y[ix],E,lu); return s["KL"],s["lamX"],s["KL"]-s["rest"],s["rest"]
sub=torch.arange(1,len(f),4); fmt=lambda s:"KL %.3f lam %.3f L %.3f N %.3f"%tuple(s)
if job=="transplant":
    S={k:split(G[k],sub) for k in nms}
    for k in nms: say(w,k,fmt(S[k]))
    grid=[0,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.7]
    for a in nms:
        la=S[a][1]; T_=np.zeros(len(grid)); n=0
        for s in chunks(len(sub),128):
            i=sub[s]; lp=(f[i]@E.T).log_softmax(-1); lq=(G[a][i]@E.T).log_softmax(-1); base=lp-la*(lp-lu); nz=lq-base; n+=len(i)
            for j,l in enumerate(grid): t=(lp-l*(lp-lu)).log_softmax(-1); q=(t+nz).log_softmax(-1); T_[j]+=float((t.exp()*(t-q)).sum())
        T_/=n; say(w,"noise of",a,"priced at lambda",dict(zip(grid,T_.round(3).tolist())),"| at the other states:",{b:round(float(np.interp(S[b][1],grid,T_)),3) for b in nms})
if job=="pyth":
    a,b=nms; A=np.zeros(6)
    for s in chunks(len(sub),128):
        i=sub[s]; lp=(f[i]@E.T).log_softmax(-1); p=lp.exp(); c=lambda g:(lambda d:(d-(p*d).sum(1,keepdim=True))*p.sqrt())((g[i]@E.T).log_softmax(-1)-lp)
        ea,eb=c(G[a]),c(G[b]); u=(lu-lp); u=(u-(p*u).sum(1,keepdim=True))*p.sqrt(); A+=[float(x.sum()) for x in (ea*ea,eb*eb,ea*eb,(ea-eb)**2,ea*u,eb*u)]
    A/=len(sub); say(w,a,"->",b,"Fisher energies before %.3f after %.3f inner %.3f moved %.3f"%tuple(A[:4]),f"| moved over (before - after) {A[3]/(A[0]-A[1]):.2f} (1 for a projection) | after = beta before + new: beta {A[2]/A[0]:.3f}, new part energy {A[1]-A[2]**2/A[0]:.3f}, cosine {A[2]/np.sqrt(A[0]*A[1]):.3f}")
if job=="readout":
    a=nms[0]; g=G[a]; b=G.get(nms[1]) if len(nms)>1 else None; gen=torch.Generator().manual_seed(0); R_={k:torch.zeros_like(g) for k in ("bias","gain+bias","linear","linear to after")}; r2=[]
    for h in (0,1):
        F_=(wi%2==h).nonzero()[:,0]; T=(wi%2!=h).nonzero()[:,0]
        for nm in ("bias","gain+bias"):
            d=g.shape[1]; sd=g[F_].std(0); th=torch.zeros(2*d); fi=F_[::2]
            ap=lambda t,x:x*(1+t[:d])+t[d:]*sd
            for it in range(3):
                x0=g[fi]; x=ap(th,x0); gr=torch.zeros(2*d,dtype=torch.float64); H=torch.zeros(2*d,2*d,dtype=torch.float64)
                for s in chunks(len(fi),128):
                    q=(x[s]@E.T).softmax(-1); p=(f[fi[s]]@E.T).softmax(-1); D=(q-p)@E; gr+=torch.cat([(D*x0[s]).sum(0),D.sum(0)*sd]).double(); vb=q@E; ys=torch.multinomial(q,6,True,generator=gen)
                    for k in range(6): r=E[ys[:,k]]-vb; J=torch.cat([r*x0[s],r*sd],1).double(); H+=J.T@J/6
                if nm=="bias": gr[:d]=0; H[:d]=0; H[:,:d]=0; H[range(d),range(d)]=1.
                H+=torch.eye(2*d)*H.diagonal().mean()*3e-2; th=th-torch.linalg.solve(H,gr).float()
            R_[nm][T]=ap(th,g[T])
        c=g[F_].mean(0); X=(g[F_]-c).double(); C=X.T@X; ev,U=torch.linalg.eigh(C); v=F_[-len(F_)//5:]; tr=F_[:-len(F_)//5]
        def ls(Y,ridge,idx): c0=g[idx].mean(0); X=(g[idx]-c0).double(); t=(Y[idx]-g[idx]).double(); m0=t.mean(0); C=X.T@X; ev,U=torch.linalg.eigh(C); B=((t-m0).T@X@U/(ev+ridge*ev.mean()))@U.T; return c0,m0.float(),B.float()
        for nm,Y in (("linear",f),("linear to after",b)):
            if Y is None: continue
            best=min(((float((g[v]+z[1]+(g[v]-z[0])@z[2].T-Y[v]).square().sum()),r) for r in (.01,.1,.3,1.,3.) for z in [ls(Y,r,tr)]))[1]; z=ls(Y,best,F_); o=g[T]+z[1]+(g[T]-z[0])@z[2].T; R_[nm][T]=o; r2.append((nm,best,round(1-float((o-Y[T]).square().sum()/(g[T]-Y[T]-(g[T]-Y[T]).mean(0)).square().sum()),3)))
    s0=split(g,sub); say(w,a,fmt(s0)); 
    if b is not None: s1=split(b,sub); say("after the stage",fmt(s1))
    for k,x in R_.items():
        if k=="linear to after" and b is None: continue
        s=split(x,sub); say("  ",k,fmt(s),f"| KL taken back {s0[0]-s[0]:.3f}"+(f" = {(s0[0]-s[0])/(s0[0]-s1[0]):.2f} of the stage's" if b is not None else f" = {(s0[0]-s[0])/s0[0]:.2f} of the loss"))
    say("held-out R2 of the displacement, ridge",r2)
