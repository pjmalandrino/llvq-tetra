"""do(c1 = 0) after the match, by one scale a group. usage: o3.py q|p|s"""
from olib import *
w=sys.argv[1]; b=Arms(w); b.tag="o3"; b.res={}; say("start")
for nm,kind in (("del","rdel"),("noise","gaus5"),("neurons","neurons")):
    A=b.weights(kind); b.put(A); am=np.ones(b.N); K=np.zeros(b.N); be=np.ones(b.N)
    for k in b.ML:
        f=b.raw(b.org,k,b.H[k]); fh=f+b.e[k]; y=b.H[k+1].norm(dim=-1,keepdim=True); q=lambda u,v:float(((u/y)[:,1:]*(v/y)[:,1:]).sum()); p,qq,r=q(f,fh),q(fh,fh),q(f,f)
        def beta(a):
            if a>=1.999 and 0: return 1.
            B=p*(1-2*a); D=B*B+4*a*qq*(1-a)*r; return (-B+max(D,0.)**.5)/(2*a*qq)
        def g(a): be[k]=beta(a); b.e[k]=be[k]*fh-f; return b.single(k,a)
        am[k],K[k]=solve(g,b.tg[k],.8 if kind!="neurons" else 1.); 
        b.m.layers[k//2].mlp.down_proj.weight.data=A[k//2]["down"]*be[k]; b.e[k]=b.raw(b.m,k,b.H[k])-f
    b.amp=am.copy(); j=b.joint(set(b.AT+b.ML)); S=b.at[1:].sum()+K.sum(); c=b.stats(am); wt=K[b.ML]/K.sum(); b.res[nm]=dict(k=j/S); say(f"{w} {nm}_c1zero S' {S:.4f} joint {j:.4f} joint/S' {j/S:.4f} | c1 {float((c[:,0]*wt).sum()):+.4f} max {abs(c[:,0]).max():.4f} e2 {float((c[:,1]*wt).sum()):.3f} rho {float((c[:,2]*wt).sum()):.3f} amp {np.median(am[b.ML]):.2f} beta {np.median(be[b.ML]):.2f} match err {abs(K[b.ML]/b.tg[b.ML]-1).max():.3f}")
