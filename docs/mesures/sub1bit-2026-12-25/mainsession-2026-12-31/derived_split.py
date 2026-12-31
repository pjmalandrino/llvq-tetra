"""Derived readings declared in P/ENERGY-DERIVED.md: contraction term C = FE (1 - rho) and residual N = XE - FE XF / FF."""
import numpy as np
z=np.load('energy.npz',allow_pickle=True); c=[str(x) for x in z['cols']]; print(c)
Y=z['Y']; g=z['g']; pr=z['pairs']            # Y: panel, node, pair, window, col
Z=(Y*g[...,None,None]).mean(1)               # panel, pair, window, col  (as the sealed reader)
ix={k:c.index(k) for k in ['XX','FF','XF','XE','FE']}
mlp=(pr[...,1]%2==1)
def terms(Zw):                               # Zw: panel, pair, col (summed over windows)
    FF,XF,XE,FE=[Zw[...,ix[k]] for k in ['FF','XF','XE','FE']]
    C=FE+FE*XF/FF; N=XE-FE*XF/FF; return C,N,XE+FE
S=Z.sum(2); C,N,U=terms(S)
print('identity gap', np.abs(C+N-U).max())
def rep(mask,name):
    Cm,Nm,Um=C[mask],N[mask],U[mask]
    print(f"{name}: pairs {mask.sum()} | C<0 {int((Cm<0).sum())} | N<0 {int((Nm<0).sum())} | sign(U)=sign(C) {int((np.sign(Um)==np.sign(Cm)).sum())} | |N|<|C| {int((np.abs(Nm)<np.abs(Cm)).sum())} | N against C {int((np.sign(Nm)!=np.sign(Cm)).sum())} | median |N|/(|C|+|N|) {np.median(np.abs(Nm)/(np.abs(Cm)+np.abs(Nm))):.3f} | sum C {Cm.sum()*1e3:.3f} sum N {Nm.sum()*1e3:.3f} (1e-3 nat)")
allm=np.ones_like(mlp,bool); rep(allm,'all 32'); rep(mlp,'MLP downstream'); rep(~mlp,'attention downstream')
no7=np.ones_like(mlp,bool); no7[[str(x) for x in z['ids']].index('q07s')]=False; rep(no7,'without q07s')
# brackets: resample panels and windows together
rng=np.random.default_rng(0); P,_,W,_=Z.shape; b=[]
for _ in range(2000):
    pi=rng.integers(0,P,P); wi=rng.integers(0,W,W); Cb,Nb,Ub=terms(Z[pi][:,:,wi].sum(2))
    b.append([(np.abs(Nb)<np.abs(Cb)).mean(), (np.sign(Ub)==np.sign(Cb)).mean(), np.abs(Nb).sum()/(np.abs(Cb).sum()+np.abs(Nb).sum()), Nb.sum()/Ub.sum()])
b=np.array(b); 
for i,n in enumerate(['share |N|<|C|','share sign set by C','pooled |N| share','sum N / sum UP']): print(n, np.percentile(b[:,i],[2.5,50,97.5]).round(3))
