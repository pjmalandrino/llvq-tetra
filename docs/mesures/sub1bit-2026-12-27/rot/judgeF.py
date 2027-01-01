"""usage: judgeF.py kinds"""
import sys,numpy as np; from pathlib import Path
S=Path(__file__).resolve().parent
def jk(a,b):  # ratio of means and its jackknife standard error over windows
    n=len(a); r=a.mean()/b.mean(); j=np.array([np.delete(a,i).mean()/np.delete(b,i).mean() for i in range(n)]); return r,((n-1)/n*((j-j.mean())**2).sum())**.5
for k in sys.argv[1].split(","):
    g=lambda t:np.load(S/f"f/{k}_{t}.npy"); r=g("plain").mean(); f=lambda x,d=r:f"{100*x.mean()/d:+.2f} ({100*x.std(ddof=1)/8**.5/d:.2f})"; L,Q={},{}; print(f"== {k} plain {r:.5f}; percent of the plain joint; r2, c of the true residual against eps(h), median over MLPs:",[round(float(np.median(x)),3) for x in (lambda e:(e[:,2]/e[:,1],e[:,3]/e[:,1]))(np.load(S/f"f/{k}_energy.npy"))])
    for b in range(4):
        F0=g(f"B{b}_0_+0") if b else np.zeros(8)
        for fd in ("rec","clean","true"):
            for s in ("1","0.5") if b==3 else ("1",):
                p,m=g(f"B{b}_{fd}_+{s}"),g(f"B{b}_{fd}_-{s}"); L[b,fd,s],Q[b,fd,s]=(p-m)/2,(p+m)/2-F0; z=L[b,fd,s]; print(f"B{b} {fd:5s} x{s:3s} F(B) {F0.mean():.5f} F(B+e) {p.mean():.5f} F(B-e) {m.mean():.5f} | L {z.mean():+.5f} = {f(z)} z {z.mean()/(z.std(ddof=1)/8**.5):+.1f}, of F(B+e) {f(z,p.mean())} | Q {Q[b,fd,s].mean():.5f} = {f(Q[b,fd,s])}")
    for fd in ("rec","clean","true"): print(fd,"L_B/L_B3:",{f"B{b}":"%.2f (%.2f)"%jk(L[b,fd,"1"],L[3,fd,"1"]) for b in range(3)},"B1+B2-B0 over B3: %.2f (%.2f)"%jk(L[1,fd,"1"]+L[2,fd,"1"]-L[0,fd,"1"],L[3,fd,"1"]),"| scale .5: L %.2f (%.2f) Q %.3f (%.3f)"%(jk(L[3,fd,"0.5"],L[3,fd,"1"])+jk(Q[3,fd,"0.5"],Q[3,fd,"1"])))
    for a,b in (("clean","rec"),("true","rec"),("clean","true")): d=L[3,a,"1"]-L[3,b,"1"]; print(f"B3 L {a} over {b}: %.2f (%.2f); difference {f(d)}"%jk(L[3,a,"1"],L[3,b,"1"]))
