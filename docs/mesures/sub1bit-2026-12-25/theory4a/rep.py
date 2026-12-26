"""Repair in first order, on the ORIGINAL model. usage: rep.py q|s|7 [splice dir]
Per block: r = -(d_mid + D* dz) with d the transported error, dz = z^'(mid) d_mid of the kept coded neurons, regressors z^ on the ORIGINAL stream,
C = E z z', B = E r z' over fit windows, dD = B (C + e)^-1 times a dose. Linear in the sources: dD = sum_i dD_i, so each source has its own repaired share.
Directions: 0 total, 1 the attention of block 0. The coded matrix D0 = D* + N; N (its code noise) is kept as it is, the solved matrix being coded in its turn."""
from lrlib import *
w=sys.argv[1]; NF=int(os.environ.get("NF",32)); m=start(w); T=1024; P=pe(m,T); O,A=splices(m,w,Path(sys.argv[2]) if len(sys.argv)>2 else None); n=len(O); tag=os.environ.get("TAG",w)
V=m.embed_tokens.weight.data; fn=lambda h:rms(h,m.norm.weight.data,m.config.rms_norm_eps)
cal=sb.grid(sb.split_ids(common.ID,common.REV,"train",R/"cache"),2048); W=cal[np.random.default_rng(0).permutation(len(cal))[:NF+3]]
FI=[torch.from_numpy(x[:T]) for x in W]; EV=wins(T,3,3); h=[m.embed_tokens(x[None]) for x in FI+EV]; nf=len(FI); z0=lambda x:torch.zeros(2,*x.shape)
d=[z0(x) for x in h]; u=[z0(x) for x in h[nf:]]                 # repaired streams; unrepaired streams (evaluation windows only)
res=lambda o,g,P:(lambda y:y+o.attn(y,P)) if g=="attn" else (lambda y:y+o.mlp(y))
def tail(l,x):
    for o in O[l:]: x=x+o.attn(x,P); x=x+o.mlp(x)
    return fn(x)
q=slice(1,T-1,4)
def kls(x,f):
    a=(f[0,q]@V.T).log_softmax(-1); return [float((a.exp()*(a-(y[q]@V.T).log_softmax(-1))).sum(-1).mean()) for y in x]
with torch.no_grad(): fh=tail(0,h[nf-1]); fe=[tail(0,x) for x in h[nf:]]
log=[]
for L in range(n):
    o,a=O[L],A[L]; f,g=res(o,"attn",P),res(a,"attn",P); mids=[]
    for i,x in enumerate(h):
        y=f(x); e=g(x)-y; S=torch.stack([e,e if L==0 else 0*e]); d[i]=J(f,x,d[i],True)+S
        if i>=nf: u[i-nf]=J(f,x,u[i-nf],True)+S
        d[i][:,:,0]=0; mids.append(y)
    I=a.W["gate"].abs().sum(1)>0; D0=a.W["down"][:,I]; b=a.swap({"gate":a.W["gate"][I],"up":a.W["up"][I]}); C=0;Bs=0;Bt=0;held=[];st=[]
    for i,y in enumerate(mids):
        z=b.z(y)[0]; out=y+o.mlp(y); s=out[0].square().sum(-1,keepdim=True).rsqrt()
        cut=(out-y)[0]-z@D0.T                                    # -(own cut + code noise)
        dz=J(b.z,y,d[i],True)[:,0]; st.append((z,s,dz,out,cut))
        if i<nf-3: zz=(z*s)[1:]; C=C+zz.T@zz; Bs=Bs+(cut*s)[1:].T@zz
    k=(nf-3)*(T-1); C=(C/k).double(); Bs=(Bs/k).double(); ev,U=torch.linalg.eigh(C); inv=lambda B,e:(B@U/(ev.clamp_min(0)+e*ev.mean()))@U.T
    N=-inv(Bs,.01); Ds=(D0.double()-N).float()                   # least-squares matrix on the original stream; N the code noise
    tot0=[]
    for i in range(nf):
        z,s,dz,out,cut=st[i]; r=-(d[i][:,0]+dz@Ds.T)
        if i<nf-3: Bt=Bt+torch.einsum("std,tk->sdk",(r*s)[:,1:],(z*s)[1:])
        else: held.append((z,s,r))
    Bt=(Bt/k).double(); best=None
    for e in (1e-3,1e-2,3e-2,1e-1,3e-1,1,10):
        X=inv(Bt,e).float(); c=sum(((r[0]-z@X[0].T)*s)[1:].square().sum(-1).mean() for z,s,r in held)/3
        if best is None or c<best[0]: best=(float(c),e,X)
    c0=float(sum((r[0]*s)[1:].square().sum(-1).mean() for z,s,r in held)/3); X=best[2]
    # share of the inherited error that the kept neurons read, per source (held windows)
    sh=[1-float(sum(((r[j]-z@X[j].T)*s)[1:].square().sum(-1).mean() for z,s,r in held)/sum((r[j]*s)[1:].square().sum(-1).mean() for z,s,r in held)) for j in (0,1)]
    F_=res(o,"mlp",P)
    def after(i,be,D):
        z,s,dz,out,cut=st[i]; c=z@D0.T-(out[0]-mids[i][0]); t=J(F_,mids[i],D,True); t[0,0]+=c; t[:,0]+=be*torch.einsum("tk,sdk->std",z,X); t[:,:,0]=0; return t
    i=nf-1; t0,t1=after(i,0.,d[i]),after(i,1.,d[i]); do=(0.,.5,1.); y=st[i][3]; K=kls(tail(L+1,torch.cat([y+t0[0]+x*(t1[0]-t0[0]) for x in do])),fh); be=do[int(np.argmin(K))]
    d=[after(i,be,x) for i,x in enumerate(d)]; un=[]
    for j in range(len(u)): X_=X; X=0*X; u[j]=after(nf+j,0.,u[j]); X=X_
    h=[x[3] for x in st]; rel=lambda t:float(np.mean([float((t[j][0,0,1:].square().sum(-1)/h[nf+j][0,1:].square().sum(-1)).mean()) for j in range(len(u))]))
    ku=kr=0
    if L%4==3 or L==n-1 or L==0:
        r=np.array([kls(tail(L+1,torch.cat([h[nf+j]+u[j][0],h[nf+j]+d[nf+j][0]])),fe[j]) for j in range(len(u))]); ku,kr=r.mean(0)
    log.append([be,best[1],1-best[0]/c0,*sh,rel(u),rel(d[nf:]),ku,kr]); say(L,f"dose {be} ridge {best[1]} read share total {sh[0]:.3f} attn0 {sh[1]:.3f} | rel err unrep {log[-1][5]:.4f} rep {log[-1][6]:.4f} | KL orig tail unrep {ku:.4f} rep {kr:.4f}")
def quad(j,D):
    a=(fe[j][0,q]@V.T).log_softmax(-1).exp(); Z=(J(fn,h[nf+j],D,True)[:,0,q]@V.T); Z=Z-(Z*a).sum(-1,keepdim=True); G=torch.einsum("spv,rpv,pv->sr",Z,Z,a)/len(a)/2; return G.double().numpy()
Gu=np.mean([quad(j,torch.stack([u[j][0]-u[j][1],u[j][1]])) for j in range(len(u))],0); Gr=np.mean([quad(j,torch.stack([d[nf+j][0]-d[nf+j][1],d[nf+j][1]])) for j in range(len(u))],0)
say("Fisher Gram (rest, attn0) unrepaired",Gu.round(4).tolist(),"repaired",Gr.round(4).tolist())
say(f"RESULT {tag} first order: E0 KL {log[-1][7]:.4f} quad {Gu.sum():.4f} | repaired KL {log[-1][8]:.4f} quad {Gr.sum():.4f} | ratio KL {log[-1][8]/log[-1][7]:.3f} quad {Gr.sum()/Gu.sum():.3f} | taken back rest {1-Gr[0,0]/Gu[0,0]:.3f} attn0 {1-Gr[1,1]/Gu[1,1]:.3f}")
np.savez(f"rep_{tag}.npz",log=np.array(log),Gu=Gu,Gr=Gr)
