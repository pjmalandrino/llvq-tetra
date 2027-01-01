"""Everything read on one (original states f, compressed states g) pair.
state(): C, C^, KL, excess, G, global lambda by three definitions, exact remainder. calib(): fits a, b, c, d."""
from lib import *
LAM=torch.tensor([0,.02,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.8,.9,1.])
def chunks(n,k=256): return (slice(a,min(a+k,n)) for a in range(0,n,k))
def original(f,y,E,lu):
    """L(lambda) of the geometric path p^(1-l) u^l: KL form and label form, plus C, V. Original model only."""
    n=len(y); kl=torch.zeros(len(LAM),dtype=torch.float64); nl=kl.clone(); C=V=H0=0.; lam=LAM.to(f.device)
    for s in chunks(n,128):
        lp=(f[s]@E.T).log_softmax(-1); p=lp.exp(); a=lp-lu; k=(p*a).sum(1); C+=float(k.sum()); V+=float(((p*a*a).sum(1)-k*k).sum()); H0+=float(-lp.gather(1,y[s,None]).sum()); ay=a.gather(1,y[s,None])[:,0]
        for j,l in enumerate(lam):
            z=(lp-l*a).logsumexp(1); kl[j]+=float((l*k+z).sum()); nl[j]+=float((l*ay+z).sum())
    return dict(C=C/n,V=V/n,nll=H0/n,L=(kl/n).numpy(),Ly=(nl/n).numpy())
def state(f,g,y,E,lu,grid=True):
    n=len(y); S={k:0. for k in "KL ex Chat Cy G num den quad along H Hq".split()}; G_=torch.tensor([0,.05,.1,.2,.3,.4,.5,.6,.7,.85,1.]); m=len(G_); a1=torch.zeros(m,dtype=torch.float64); a2=a1.clone(); lam=G_.to(f.device)
    for s in chunks(n,128):
        lp=(f[s]@E.T).log_softmax(-1); lq=(g[s]@E.T).log_softmax(-1); p,q=lp.exp(),lq.exp(); d=lp-lq; yy=y[s,None]
        S["KL"]+=float((p*d).sum()); S["ex"]+=float(d.gather(1,yy).sum()); S["Chat"]+=float((q*(lq-lu)).sum()); S["Cy"]+=float((p*(lp-lu)).sum()); S["H"]+=float(-(p*lp).sum()); S["Hq"]+=float(-(q*lq).sum())
        S["G"]+=float((q*(lq-lu)).sum()-(lq-lu).gather(1,yy).sum())
        a=lp-lu; a=a-(p*a).sum(1,keepdim=True); e=-d; e=e-(p*e).sum(1,keepdim=True); v=(p*a*a).sum(1); c=(p*a*e).sum(1)
        S["num"]-=float(c.sum()); S["den"]+=float(v.sum()); S["quad"]+=float((p*e*e).sum()/2); S["along"]+=float((c*c/v).sum()/2)
        if grid:
            for j,l in enumerate(lam):                     # exact split KL(p||q) = L(l) + KL(p_l||q) + cross; the cross term is a1-a2
                if j==0: continue
                t=lp-l*(lp-lu); t=t-t.logsumexp(1,keepdim=True); r=t-lq; pl=t.exp(); a1[j]+=float((p*r).sum()); a2[j]+=float((pl*r).sum())
    S={k:v/n for k,v in S.items()}; S["lamF"]=S["num"]/S["den"]
    if grid:
        x=((a1-a2)/n).numpy()[1:]; l=G_.numpy()[1:]; S["cross"]=x; i=np.where((x[:-1]>0)&(x[1:]<=0))[0]; i2=np.where((x[:-1]<0)&(x[1:]>=0))[0]; j=(list(i)+list(i2)+[None])[0]
        if j is None: S["lamX"]=S["rest"]=float("nan")
        else: t=x[j]/(x[j]-x[j+1]); S["lamX"]=l[j]+t*(l[j+1]-l[j]); r=(a2/n).numpy()[1:]; S["rest"]=r[j]+t*(r[j+1]-r[j])
    return S
def nll(g,y,E,lu,tau,be,bias=None,deriv=False):
    n=len(y); L=0.; gr=np.zeros(2); Hs=np.zeros((2,2))
    for s in chunks(n):
        lq=(g[s]@E.T).log_softmax(-1); lq=lq if bias is None else lq+bias; z=(tau*lq+be*lu).log_softmax(-1); L+=float(-z.gather(1,y[s,None]).sum())
        if deriv:
            q=z.exp(); A=[lq,lu.expand_as(lq)]; M=[(q*a).sum(1) for a in A]; gr+=[float((M[i]-A[i].gather(1,y[s,None])[:,0]).sum()) for i in (0,1)]
            for i,j in ((0,0),(0,1),(1,1)): Hs[i,j]+=float(((q*A[i]*A[j]).sum(1)-M[i]*M[j]).sum()); Hs[j,i]=Hs[i,j]
    return (L/n,gr/n,Hs/n) if deriv else L/n
DIR={"a":np.array([[1.],[0.]]),"b":np.eye(2),"c":np.array([[1.],[-1.]])}
def fit(g,y,E,lu,D,it=5):
    x=np.array([1.,0.])
    for _ in range(it): _,gr,Hs=nll(g,y,E,lu,*x,deriv=True); x=x-D@np.linalg.solve(D.T@Hs@D,D.T@gr)
    return x
def freqbias(f,g,E):
    """log mean p - log mean q over the tokens: one closed-form offset a word, teacher against student"""
    P=Q=0
    for s in chunks(len(f)): P=P+(f[s]@E.T).softmax(-1).sum(0); Q=Q+(g[s]@E.T).softmax(-1).sum(0)
    return ((P/len(f)+1e-7).log()-(Q/len(f)+1e-7).log())
def calib(f,g,y,E,lu,w,FP):
    """w: window index of each token; two-fold by parity of the window. returns excess after each correction, read on the unseen half"""
    out={k:0. for k in ("raw","a","b","c","d")}; X={}
    for h in (0,1):
        F_,T_=w%2==h,w%2!=h; fr=float(T_.float().mean())
        out["raw"]+=fr*nll(g[T_],y[T_],E,lu,1,0)
        for k,D in DIR.items(): x=fit(g[F_],y[F_],E,lu,D); X[k+str(h)]=x.round(4).tolist(); out[k]+=fr*nll(g[T_],y[T_],E,lu,*x)
        out["d"]+=fr*nll(g[T_],y[T_],E,lu,1,0,bias=freqbias(f[F_],g[F_],E))
    return {k:v-FP for k,v in out.items()},X
def flat(F_,X,st):
    n,T,d=F_.shape; i=torch.arange(0,T,st); y=torch.stack(X)[:,1:][:,i].reshape(-1).long().to(DEV); w=torch.arange(n).repeat_interleave(len(i)).to(DEV); return F_[:,i.to(DEV)].reshape(-1,d),y,w,i.to(DEV)

DN=["unigram","own mean","other token","temperature","permuted uni","random dir"]
def spec(f,g,E,lu,seed=0):
    """Specificity, one frame. Share of the error's Fisher energy (true KL quadratic at the original) along one direction a token, for six directions; the same with ONE coefficient for all tokens;
    and what a second direction adds once temperature (minus the logits) is taken. random dir: Gaussian state through the head."""
    n=len(f); G=torch.Generator().manual_seed(seed); V=len(lu); pm=torch.randperm(V,generator=G).to(f.device); sf=torch.zeros(V,device=f.device); 
    for s in chunks(n): sf+=(f[s]@E.T).log_softmax(-1).sum(0)
    sf/=n; k=len(DN); D1=np.zeros(k); D2=np.zeros(k); num=np.zeros(k); den=np.zeros(k); inc=np.zeros(k); T=0.; sh=n//3+7
    for s in chunks(n,96):
        lp=(f[s]@E.T).log_softmax(-1); p=lp.exp(); r=p.sqrt(); b=len(lp); ix=(torch.arange(n)[s]+sh)%n; lo=(f[ix.to(f.device)]@E.T).log_softmax(-1); z=(torch.randn(b,f.shape[1],generator=G).to(f)*f[s].std(0))@E.T
        cen=lambda x:(x-(p*x).sum(1,keepdim=True))*r
        e=cen((g[s]@E.T).log_softmax(-1)-lp); T+=float(e.square().sum()); t0=cen(-lp); v0=t0.square().sum(1); c0=(e*t0).sum(1)
        for j,d in enumerate((lu-lp,sf-lp,lo-lp,-lp,lu[pm]-lp,z)):
            d=cen(d); v=d.square().sum(1); c=(e*d).sum(1); D1[j]+=float((c*c/v).sum()); num[j]+=float(c.sum()); den[j]+=float(v.sum())
            if j!=3: q=d-((d*t0).sum(1)/v0)[:,None]*t0; vq=q.square().sum(1); inc[j]+=float(((e*q).sum(1)**2/vq.clamp_min(1e-9)).sum())
    return dict(quad=T/n/2,per_token=(D1/T).round(3).tolist(),one_coef=(num**2/den/T).round(3).tolist(),added_to_temp=(inc/T).round(3).tolist())
