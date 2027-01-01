"""P1 to P5 of HYPOTHESES.md, on stored arrays. usage: check_stored.py > check_stored.out"""
import numpy as np
from pathlib import Path
D=Path.home()/"llvq-sub1bit-runs/theory10/derive2"; P=Path.home()/"llvq-sub1bit-runs/autoquant/sub1/prices"
att=np.arange(2,56,2); mlp=np.arange(3,56,2)
z=np.load(D/"S/struct.npz"); print("P1 road, kinds F Q CUT REFIT; Drho = DQ - DC, DM = DF - DC; J (nat) from kl")
def sp(G,a,b): a,b=np.array(a),np.array(b); return np.einsum("i,...ij,j->...",a,G,b)
F,Q,C,Rf=np.eye(4); M=F-C; rho=Q-C
kl=z["kl"].mean(-1); nets=[str(x) for x in z["nets"]]
for i,c in enumerate(z["conf"]):
    G=z["road"][:,i].sum(0); L=dict(zip(nets,kl[:,i].mean(0))); x=sp(G,rho,M); on=G[:,0,0]>0
    o=[]
    for nm,g in (("att",att),("mlp",mlp),("all",np.arange(2,56))):
        g=g[on[g]]
        if len(g): o.append(f"{nm} n {len(g)} positive {(x[g]>0).sum()} pooled cos {x[g].sum()/np.sqrt(sp(G,rho,rho)[g].sum()*sp(G,M,M)[g].sum()):+.3f} 2<rho,M>/|DF|2 {2*x[g].sum()/G[g,0,0].sum():+.3f}")
    print(str(c),f"J {L['CUT']-L['REAL']-L['FS']+L['RECON']:+.3f}",*o,sep=" | ")
G=z["road"][:,0].sum(0); e=lambda v:sp(G,v,v)[2:].sum()/G[2:,0,0].sum(); pr=lambda v:sp(G,v,F)[2:].sum()/G[2:,0,0].sum()
for n,v in (("FS",F),("RECON",F+Q-C),("REFIT",Rf),("CUT",C),("REAL",Q)): print(f"   {n:6s} loss {kl[:,0,nets.index(n)].mean():.3f} response energy/|DF|2 {e(v):.3f} projection on DF {pr(v):+.3f}")
f=np.load(D/"S/fit.npz"); S=f["S"].sum(0)[0]; r=Rf-C
g=np.arange(1,56,2); a=sp(S,r,M)[g]; b=sp(S,r,r)[g]; print(f"P2 <r,M*>/|r|^2 pooled MLP blocks 0-27 {a.sum()/b.sum():.3f}; per block min {min(a/b):.3f} median {np.median(a/b):.3f} max {max(a/b):.3f}; share of |M*|^2 imitated {b.sum()/sp(S,M,M)[g].sum():.3f}")
u=np.load(D/"U/shape.npz"); src=[str(x) for x in u["src"]]; co=u["coherence"]; print("P3 coherence median [min, max] over windows:",{s:(round(float(np.median(co[:,j])),3),round(float(co[:,j].min()),3),round(float(co[:,j].max()),3)) for j,s in enumerate(src)})
# P4
E2=sp(S,Q-F,Q-F); R=np.median(u["resp"],0); doses=u["doses"]; H=np.median(u["herr"][...,3,:],-1).mean(0) # src,dose,gain
def rec(c,g,s,k0=1):
    D_=0.
    for k in range(k0,56):
        if k>1: x=-c[k]+np.sqrt(np.maximum(c[k]**2+g[k]**2-1,0)); D_=D_*(1+2*s*c[k]*x+s*s*x*x)
        D_+=E2[k]
    return D_
for i,s in enumerate(src):
    for j,t in enumerate(doses): c,g=R[i,j,:,0],R[i,j,:,1]; print(f"P4 {s:4s} dose {t:.2f} amplification of the final hidden error: predicted {np.sqrt(rec(c,g,1)/rec(c,g,0)):.2f} measured {H[i,j,1]/H[i,j,0]:.2f}")
T=np.load(D/"T/dose.npz"); tn=[str(x) for x in T["nets"]]; h=np.median(T["herr"][:,:,3],-1).mean(0)
for t,j in ((.03,0),(.3,1),(1.,2)):
    c,g=R[0,j,:,0],R[0,j,:,1]; print(f"P4b COD dose {t}:"," ".join(f"a={a:g} pred {np.sqrt(rec(c,g,1+a)/rec(c,g,0)):.2f} meas {h[tn.index(f't{t:g}_a{a:g}')]/h[tn.index(f't{t:g}_a-1')]:.2f}" for a in (-.75,-.5,-.25,0,.25)))
    x=-c[2:]+np.sqrt(np.maximum(c[2:]**2+g[2:]**2-1,0)); print(f"    s* = -c/x by quarter of depth:",[round(float(np.median((-c[2:]/x)[a:a+14])),2) for a in (0,14,28,40)],"x:",[round(float(np.median(x[a:a+14])),2) for a in (0,14,28,40)])
for n,k in (("R","KH"),("L","KP")):
    q=np.load(P/f"{n}.npz"); v=q[n].sum((0,1))/(2*q[k]); print(f"P5 sum {n}/(2 {k}): sums {q[n].sum((0,1)).mean():.3f} {q[k].mean():.3f} ratio of means {q[n].sum((0,1)).mean()/2/q[k].mean():.3f} windows {v.min():.3f} to {v.max():.3f}")
