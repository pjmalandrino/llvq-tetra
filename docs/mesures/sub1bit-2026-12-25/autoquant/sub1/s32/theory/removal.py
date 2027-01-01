"""P7, P8, P9 of HYPOTHESES.md on the .5 b/w container, CPU, train windows of N/lot.json. usage: removal.py <n_windows> > removal.out
Coders: REAL = the container; PRUNE = CUT (original weights on the kept structure); NOISE = white Gaussian noise on every matrix of a group, one level a group,
clean error energy matched to the container's on the first window. For each: L(live), L(fixed sources). ../../../../theory10/derive2/S/structure.py is imported unchanged; nothing is written outside this folder."""
import os,sys,time,copy
os.environ.update(DEV="cpu",HF_HUB_OFFLINE="1",OMP_NUM_THREADS="2",VECLIB_MAXIMUM_THREADS="2"); sys.dont_write_bytecode=True
sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/S")
import numpy as np,torch,structure as s,types; torch.set_num_threads(2); torch.set_grad_enabled(False)
from structure import dv,gain,fixed; from pathlib import Path
OUT=Path(__file__).resolve().parent/"removal.npz"; NW=int(sys.argv[1]); t0=time.time(); say=lambda *a:print(f"[{time.time()-t0:5.0f}]",*a,flush=True)
L=s.load(); P,_=s.parts(); s.attach(P); torch.set_num_threads(2); X=L.lot16()[:NW]; say("loaded, threads",torch.get_num_threads())
NZ=types.SimpleNamespace(layers=copy.deepcopy(L.org.layers)); MAT={0:"qkvo",1:("gate","up","down")}; BASE={}
def setnoise(k,sig):
    for t in MAT[k%2]:
        m=NZ.layers[k//2].get_submodule(L.PATHS[t]); w=L.org.layers[k//2].get_submodule(L.PATHS[t]).weight.data; g=torch.Generator().manual_seed(1000*k+ord(t[0]))
        m.weight.data=w+sig*w.pow(2).mean().sqrt()*torch.randn(w.shape,generator=g,dtype=w.dtype)
def gram(V,wt): A=torch.stack([v[0,1:].double()*wt for v in V]).flatten(1); return (A@A.T).numpy()
NAMES=("d","F*","Q*","C*","R*","F","Q","C"); G=np.zeros((NW,2,2,56,8,8)); GN=np.zeros((NW,2,56,5,5)); K=[]; SIG=np.zeros(56)
for w in range(NW):
    c,net,src,oH=gain.setup(torch.from_numpy(X[w:w+1])); H=c["H"]; N=net.N; net.M=(L.org,L.cod,s.CUT,s.REF,NZ); ks=range(1,N); say("window",w,"clean pass")
    V={j:{k:net.raw(j,k,H[k]) for k in ks} for j in (2,3)}; V[0]=oH; V[1]={k:src[k]+oH[k] for k in ks}
    if w==0:
        for k in ks:
            goal=float(net.zero(src[k])[0,1:].double().pow(2).sum()); a=.5
            for it in range(5):
                setnoise(k,a); e=float((net.raw(4,k,H[k])-oH[k])[0,1:].double().pow(2).sum()); r=goal/e
                if abs(r-1)<.02: break
                a*=r**.5
            SIG[k]=a; assert .8<r<1.25,(k,r)
        say("noise levels set: median",round(float(np.median(SIG[1:])),3),"range",SIG[1:].min().round(3),SIG[1:].max().round(3))
    V[4]={k:net.raw(4,k,H[k]) for k in ks}
    def live(j,see=None):
        h=H[1]
        for k in ks:
            y=net.raw(j,k,h)
            if see: see(k,h,y)
            h=net.fix(h+y,k)
        return h
    def fs(j,see=None):
        h=H[1]
        for k in ks:
            y=net.raw(0,k,h)
            if see: see(k,h,y)
            h=net.fix(h+y+(V[j][k]-oH[k]),k)
        return h
    wt=lambda k,u: 1/H[k][0,1:].double().norm(dim=-1,keepdim=True) if u else 1.
    def see(i):
        def f(k,h,y):
            v=[h-H[k],V[0][k],V[1][k],V[2][k],V[3][k],net.raw(0,k,h) if i==0 else y,net.raw(1,k,h) if i else y,net.raw(2,k,h)]
            for u in (0,1): G[w,i,u,k]=gram(v,wt(k,u))
        return f
    def seen(k,h,y):
        v=[h-H[k],V[0][k],V[4][k],net.raw(0,k,h),y]
        for u in (0,1): GN[w,u,k]=gram(v,wt(k,u))
    row={}; m=lambda h:fixed.metrics(net,c,h)[0]
    def none(j): h=H[1]*1.; h=H[N]+sum(net.zero(V[j][k]-oH[k]) for k in ks); return h
    for nm,h in (("REAL",lambda:live(1,see(0))),("REAL_FS",lambda:fs(1,see(1))),("PRUNE",lambda:live(2)),("PRUNE_FS",lambda:fs(2)),("NOISE",lambda:live(4,seen)),("NOISE_FS",lambda:fs(4)),("REAL_none",lambda:none(1)),("NOISE_none",lambda:none(4))):
        q=h(); row[nm]=m(q); row[nm+"_h"]=float(((q-H[N])[0,1:].norm(dim=-1)/H[N][0,1:].norm(dim=-1)).median()); say(nm,"loss %.4f"%row[nm].mean(),"hidden error %.3f"%row[nm+"_h"])
    K.append(row)
    np.savez(OUT,G=G[:w+1],GN=GN[:w+1],sig=SIG,names=NAMES,**{n:np.array([r[n] for r in K]) for n in K[0]})
    del c,net,src,oH,H,V
f=np.load(s.FD/"fixed.npz")["kl"][:NW,:2].mean(-1); say("gate, F/fixed.npz REAL and FS on the same windows:",f.round(4).tolist())
