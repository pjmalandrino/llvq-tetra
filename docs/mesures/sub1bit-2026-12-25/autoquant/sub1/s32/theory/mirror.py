"""Mirror test of HYPOTHESES-2.md. Q_t = F + t E, E of the real coder (j = 1) or of CUT (j = 2). CPU, train windows. usage: mirror.py <n_windows> > mirror.out"""
import os,sys,time
os.environ.update(DEV="cpu",HF_HUB_OFFLINE="1",OMP_NUM_THREADS="2",VECLIB_MAXIMUM_THREADS="2"); sys.dont_write_bytecode=True
sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/S")
import numpy as np,torch,structure as s; torch.set_grad_enabled(False)
from structure import gain,fixed; from pathlib import Path
OUT=Path(__file__).resolve().parent/"mirror.npz"; NW=int(sys.argv[1]); T=(.5,.25,-.25,-.5); t0=time.time(); say=lambda *a:print(f"[{time.time()-t0:5.0f}]",*a,flush=True)
L=s.load(); P,_=s.parts(); s.attach(P); torch.set_num_threads(2); X=L.lot16()[:NW]; K=np.zeros((NW,2,4,2,256)); HE=np.zeros((NW,2,4,2)); A=np.zeros((NW,2,4,56,3))
for w in range(NW):
    c,net,src,oH=gain.setup(torch.from_numpy(X[w:w+1])); H=c["H"]; N=net.N; net.M=(L.org,L.cod,s.CUT)
    for i,j in enumerate((1,2)):
        e={k:net.raw(j,k,H[k])-oH[k] for k in range(1,N)}
        for q,t in enumerate(T):
            for f in (0,1):
                h=H[1]
                for k in range(1,N):
                    o=net.raw(0,k,h)
                    if f: E=e[k]
                    else:
                        E=net.raw(j,k,h)-o; a,b=((x[0,1:].double()) for x in (o-oH[k],E-e[k])); A[w,i,q,k]=[float((a*a).sum()),t*float((a*b).sum()),t*t*float((b*b).sum())]
                    h=net.fix(h+o+t*E,k)
                K[w,i,q,f]=fixed.metrics(net,c,h)[0]; HE[w,i,q,f]=float(((h-H[N])[0,1:].norm(dim=-1)/H[N][0,1:].norm(dim=-1)).median())
            say("window",w,("coder","CUT")[i],f"t {t:+.2f} live {K[w,i,q,0].mean():.4f} fixed {K[w,i,q,1].mean():.4f} ratio {K[w,i,q,1].mean()/K[w,i,q,0].mean():.3f} hidden {HE[w,i,q,0]:.3f} {HE[w,i,q,1]:.3f}")
    np.savez(OUT,kl=K[:w+1],h=HE[:w+1],A=A[:w+1],t=T)
print("means over",NW,"windows")
for i in (0,1):
    r=K[:,i].mean((0,-1)); q=r[:,1]/r[:,0]; a=A[:,i].sum(0)[:,2:].sum(1); print(("coder","CUT")[i],"ratios at",T,q.round(3).tolist(),"response gain a",(a[:,1]/a[:,0]).round(3).tolist(),"| M4 |sum|/|diff| of logs, t .5 and .25:",round(abs(np.log(q[0]*q[3]))/abs(np.log(q[0]/q[3])),3),round(abs(np.log(q[1]*q[2]))/abs(np.log(q[1]/q[2])),3))
