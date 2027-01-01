"""C (derivation agent, PREDICTIONS-3): the coder's input covariance swapped at one displacement. T, every group alone, stream of T rtn3 (own, x1), train windows. dW = z A, z Gaussian: S = (H + .01 mean diag)^-1, identity, H; every matrix brought to the same Hessian-metric error as 3-bit rounding's (one scale a matrix). H on the 32 train windows, position 0 included. usage: swap.py q"""
import sys; from bench4 import *; from scipy.linalg import solve_triangular
exec((SY/"pred.py").read_text().split("def measure")[1].join(["def measure",""]).split("def fit3m")[0]); setnet("T"); setkind("rtn3"); P=torch.load(FD/"v3_T_rtn3.pt",map_location=DEV); h=b.org.embed_tokens(X); d=torch.zeros_like(h); g3=torch.Generator(device=DEV).manual_seed(31); rg=np.random.default_rng(43); R={s:[] for s in ("rtn3","invH","I","H")}; bins=[]
for k in range(N):
    B=b.org.layers[k//2]; C={}; hk=[B.get_submodule(ch.PATHS[t]).register_forward_pre_hook(lambda m,z,t=t:C.__setitem__(t,C.get(t,0)+dbl((lambda y:y.T@y)(z[0].reshape(-1,z[0].shape[-1]))))) for t in NAMES(k)]
    g=bat(lambda x:b.raw(b.org,k,x),h); [x.remove() for x in hk]; G=bat(lambda x:b.raw(b.org,k,x),h+d)-g
    if b.amp[k]==0: d=z0(d+G); h=h+g; continue
    o=P[k]; e_=coder(k)(h)-g; y=d+(G if o["Qp"] is None else G-G@o["Qp"].T)+e_
    if o["Qp"] is not None: y=y+mem(o,e_+g@o["Q"].T-o["b"]*h.norm(dim=-1,keepdim=True),G,g,torch.randn(G.shape,generator=g3,device=DEV),"m")
    if o["Qp"] is not None:
        real={t:b.m.layers[k//2].get_submodule(ch.PATHS[t]).weight.data for t in NAMES(k)}
        for s in R:
            for t in NAMES(k):
                if s=="rtn3": continue
                w0=B.get_submodule(ch.PATHS[t]).weight.data; H_=(C[t]/(len(X)*T)).numpy(); D=dbl(real[t]-w0).numpy(); L=np.linalg.cholesky(H_+np.eye(len(H_))*.01*np.trace(H_)/len(H_)); z=rg.standard_normal(D.shape); z=solve_triangular(L,z.T,lower=True,trans="T").T if s=="invH" else z@L.T if s=="H" else z; m_=lambda Y:float(((Y@H_)*Y).sum())
                b.m.layers[k//2].get_submodule(ch.PATHS[t]).weight.data=w0+torch.from_numpy(z*(m_(D)/m_(z))**.5).float().to(DEV)
            p=fitQ(k,h,g); c=coder(k); e0=c(h)-g; q=h.norm(dim=-1,keepdim=True); eps=e0+g@p["Q"].T-p["b"]*q; ep0=flat(eps/q); measure(k,h,g,e0,eps,p,c,lambda y:bat(lambda x:b.raw(b.org,k,x),y),d,q,ep0,ep0.square().sum(-1),flat(g).square().sum(-1),0,1.,R[s],bins)
            for t in NAMES(k): b.m.layers[k//2].get_submodule(ch.PATHS[t]).weight.data=real[t]
    d=z0(y); h=h+g
A={s:np.array(v) for s,v in R.items()}; np.savez(SY/"d/swap_T_rtn3.npz",**A)
for nm,sel in (("all",lambda k:k>=0),("attention",lambda k:k%2==0),("MLP",lambda k:k%2==1)):
    m=sel(A["I"][:,0]); c=np.stack([A[s][m,5] for s in ("invH","I","H")]); r=np.stack([A[s][m,8] for s in ("invH","I","H")]); say("SWAP",nm,"n",int(m.sum()),"c medians invH I H",np.median(c,1).round(3).tolist(),"rtn3",round(float(np.median(A["rtn3"][m,5])),3),"| rms spread of c over S",round(float(np.sqrt(c.var(0,ddof=1).mean())),3),"| r2 medians",np.median(r,1).round(3).tolist(),"rtn3",round(float(np.median(A["rtn3"][m,8])),3),"| order invH > I > H on",int(((r[0]>r[1])&(r[1]>r[2])).sum()),"| invH > H on",int((r[0]>r[2]).sum()))
