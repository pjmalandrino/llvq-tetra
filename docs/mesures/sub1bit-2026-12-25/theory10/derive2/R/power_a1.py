"""why A1 has two brackets: share of draws in which sign(predictor) beats the constant "negative", four readings, on the sizes and window noise of the 7 old panels (P/one.npz, already read)"""
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/R")
from read_rest import *; import read_p; read_p.NDR=400
z=np.load(PD/"one.npz"); c=[str(x) for x in z["cols"]]; Ro=z["Y"][1:].mean(1)[...,c.index("E_rest")]; Uo=z["Y"][1:].mean(1)[...,c.index("E_up")]; g=np.random.default_rng(1)
m=Ro.mean(2); s=Ro.std(2,ddof=1)/4; k=abs(m)>2*s; print("old 28: negative",(m<0).mean(),"resolved",k.sum(),"negative among resolved",(m[k]<0).mean(),"weighted share negative",abs(m)[m<0].sum()/abs(m).sum())
for name,size,err in (("perfect",1,0),("",1,.1),("",1,.2),("",1,.35),("",1,.5),("null: const-like noise",0,1),("null: 75% negative",-1,0)):
  o=[]
  for _ in range(60):
    i=g.integers(0,7,18); R=Ro[i]; M=R.mean(2); q=np.sqrt((M**2).mean()); e=M*size+err*q*g.standard_normal((18,4))
    if size<0: e=np.where(g.random((18,4))<.75,-1,1)*abs(M)
    kk=abs(M)>2*R.std(2,ddof=1)/4
    def f(p,w,_):
      r=R[p][:,:,w].mean(2); h=(r*e[p]>0)*1.; n=(r<0)*1.; a=abs(r); K=kk[p]; r0=M[p]
      return (h.mean()-n.mean(), ((h-n)*K).sum()/K.sum(), ((h-n)*a).sum()/a.sum(), ((r0*e[p]>0)*1.-(r0<0)).mean())
    p,lo,hi=boot(f,np.arange(18),16); o.append(np.r_[p,lo>0,hi<0])
  o=np.mean(o,0); print(f"{name:24} {size} {err} diff",o[:4].round(2),"sep>0",o[4:8].round(2),"sep<0",o[8:].round(2),"(count, resolved, weighted, count quad-only)")
