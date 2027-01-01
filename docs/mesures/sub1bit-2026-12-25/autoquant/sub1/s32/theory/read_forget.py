"""Q1, Q2 of HYPOTHESES-3.md on removal.npz. usage: read_forget.py > read_forget.out"""
import numpy as np
z=np.load("removal.npz"); G=z["G"].sum(0); I=np.eye(8); n=[str(x) for x in z["names"]]; v=lambda s:I[n.index(s)]; Fs=v("F*"); DF=v("F")-Fs; e=v("Q*")-Fs; d=v("d"); sp=lambda g,a,b:np.einsum("i,...ij,j->...",a,g,b)
for r,rn in enumerate(("real","fixed")):
    for u in (0,1):
        for nm,s in (("att",slice(2,56,2)),("mlp",slice(3,56,2))):
            g=G[r,u][s]; a,b,c,f=sp(g,DF,Fs),sp(g,Fs,e),sp(g,DF,e),sp(g,Fs,Fs); print(f"{rn} road weight {u} {nm}: Q1 -<DF,F*> > 0 in {(a<0).sum()}/{len(a)}, pooled {-a.sum()/f.sum():.3f} of |F*|2 | cos(e,F*) {b.sum()/np.sqrt(f.sum()*sp(g,e,e).sum()):+.3f} | Q2 share of <DF,e> through F* {(a*b/f).sum()/c.sum():.3f} | <DF,e> over <d,e> {c.sum()/sp(g,d,e).sum():.2f}")
