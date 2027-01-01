"""P7, P8, P9 (and energy budget) from removal.npz. usage: read_removal.py > read_removal.out"""
import numpy as np
z=np.load("removal.npz"); G=z["G"].sum(0); n=[str(x) for x in z["names"]]; I=dict(zip(n,np.eye(8))); att=np.arange(2,56,2); mlp=np.arange(3,56,2)
d,Fs,Qs,Cs,Rs,F,Q,C=[I[x] for x in ("d","F*","Q*","C*","R*","F","Q","C")]; Ms,M=Fs-Cs,F-C; e=Qs-Fs; dF,dQ,dC=F-Fs,Q-Qs,C-Cs; dM=dF-dC; rho=dQ-dC
sp=lambda g,a,b:np.einsum("i,...ij,j->...",a,g,b); cos=lambda g,a,b,s:sp(g,a,b)[s].sum()/np.sqrt(sp(g,a,a)[s].sum()*sp(g,b,b)[s].sum())
print("windows",len(z["G"]))
for r,rn in ((0,"REAL"),(1,"FS")):
    for u,un in ((0,"raw"),(1,"token-normalised")):
        g=G[r,u]; print(f"-- road {rn}, {un}")
        for nm,s in (("att",att),("mlp",mlp)):
            t=sp(g,-Ms,dM)[s]; rh=(sp(g,Ms,M)/np.where(sp(g,Ms,Ms)>0,sp(g,Ms,Ms),1))[s]
            print(f" {nm}: P7a |M(h)|2/|M*|2 {sp(g,M,M)[s].sum()/sp(g,Ms,Ms)[s].sum():.3f} | P7b <-M*,DM> > 0 {(t>0).sum()}/{len(s)} ; <e,DM> > 0 {(sp(g,e,dM)[s]>0).sum()}/{len(s)} | P7c rho median {np.median(rh):.2f} [{rh.min():.2f}, {rh.max():.2f}] | P8 cos(d,DC) {cos(g,d,dC,s):+.3f} cos(d,DM) {cos(g,d,dM,s):+.3f} cos(d,DF) {cos(g,d,dF,s):+.3f} cos(d,DQ) {cos(g,d,dQ,s):+.3f} cos(d,e) {cos(g,d,e,s):+.3f}")
            E=sp(g,d,d)[s].sum(); print("      energy per |d|^2, pooled: "+" ".join(f"{k} {v/E:+.3f}" for k,v in dict(dF2=sp(g,dF,dF)[s].sum(),dQ2=sp(g,dQ,dQ)[s].sum(),dC2=sp(g,dC,dC)[s].sum(),dM2=sp(g,dM,dM)[s].sum(),e2=sp(g,e,e)[s].sum(),d_dF=2*sp(g,d,dF)[s].sum(),d_dQ=2*sp(g,d,dQ)[s].sum(),d_dM=2*sp(g,d,dM)[s].sum(),d_e=2*sp(g,d,e)[s].sum(),e_dF=2*sp(g,e,dF)[s].sum(),e_dQ=2*sp(g,e,dQ)[s].sum(),e_dM=2*sp(g,e,dM)[s].sum()).items()))
            q=lambda uu:2*sp(g,d,uu)[s].sum()+sp(g,uu,uu)[s].sum(); print(f"      net growth of |d|^2: original answer F(h)-F* {q(dF)/E:+.3f}, FS e+DF {q(e+dF)/E:+.3f}, REAL e+DQ {q(e+dQ)/E:+.3f}, e+DC {q(e+dC)/E:+.3f}, silence only e {q(e)/E:+.3f}")
g=G[0,1]; r=Rs-Cs; s=np.arange(1,56,2); print("P2 again with the builder's token weight (post hoc): <r,M*>/|r|^2",round(sp(g,r,Ms)[s].sum()/sp(g,r,r)[s].sum(),3),"raw",round(sp(G[0,0],r,Ms)[s].sum()/sp(G[0,0],r,r)[s].sum(),3))
N=z["GN"].sum(0); J=np.eye(5); E=J[2]-J[1]; a=J[3]-J[1]; b=J[4]-J[2]
for u in (0,1):
    for nm,s in (("att",att),("mlp",mlp)): g=N[u]; D=b-a; print(f"NOISE road, weight {u}, {nm}: |DN|2/|DF|2 {sp(g,b,b)[s].sum()/sp(g,a,a)[s].sum():.3f} projection of DN on DF {sp(g,b,a)[s].sum()/sp(g,a,a)[s].sum():.3f} cos(d,DN) {cos(g,J[0],b,s):+.3f} cos(d,DF) {cos(g,J[0],a,s):+.3f} <e,DE> cos {cos(g,E,D,s):+.3f} |e|2/|F*|2 {sp(g,E,E)[s].sum()/sp(g,J[1],J[1])[s].sum():.3f}")
for k in ("REAL","REAL_FS","REAL_none","PRUNE","PRUNE_FS","NOISE","NOISE_FS","NOISE_none"): print(f"{k:11s} loss {z[k].mean():.4f} by window {z[k].mean(-1).round(3).tolist()} hidden {z[k+'_h'].mean():.3f}")
for k in ("REAL","PRUNE","NOISE"): print(k,"FS / live",round(z[k+"_FS"].mean()/z[k].mean(),3))
print("== exact split of |DF + e|^2 - |DQ + e|^2 (FS minus live, same h), per |d|^2: -2<DF,DE> (odd in E) and |e|^2 - |E(h)|^2 (even in E); then 2<d, DF - DQ>")
def split(g,d_,Fst,Qst,Fh,Qh,s):
    a=Fh-Fst; b=Qh-Qst; e_=Qst-Fst; D=b-a; Eh=Qh-Fh; E=sp(g,d_,d_)[s].sum(); return [x/E for x in (-2*sp(g,a,D)[s].sum(),(sp(g,e_,e_)-sp(g,Eh,Eh))[s].sum(),2*sp(g,d_,a-b)[s].sum())]
for u in (0,1):
    for nm,s in (("att",att),("mlp",mlp)):
        x=split(G[0,u],d,Fs,Qs,F,Q,s); y=split(N[u],J[0],J[1],J[2],J[3],J[4],s); print(f" weight {u} {nm}: coder odd {x[0]:+.3f} even {x[1]:+.3f} with d {x[2]:+.3f} | NOISE odd {y[0]:+.3f} even {y[1]:+.3f} with d {y[2]:+.3f}")
