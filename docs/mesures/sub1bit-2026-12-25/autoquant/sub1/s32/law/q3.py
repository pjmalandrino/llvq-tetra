"""Question 3: the models of HYPOTHESES.md, leave one arm out. Everything with a scale here is FITTED ON THE LOT IT NAMES."""
from data import *
from itertools import combinations
b,k,g=x_values(); TRUE=(b[:,0:1]-k[:,0]).mean(0); GX=g.mean(0); SX=k[:,4].mean(0); t=np.sqrt(r); db=np.nan_to_num((SIZE-SIZE[I,h][:,None])/1e6)
W=dict(R=SL["R"],L=SL["L"],REP=SL["REP"],HLR=SL["HLR"]); c=sh[:,None]
arr=lambda f:np.array([f(LEV[a]).sum() for a in ARMS]); at=lambda M:arr(lambda x:M[I,x])
y={l:np.array([real(a,l).mean() if real(a,l) is not None else np.nan for a in ARMS]) for l in("F","V20","C4")}
def loo(F,Y):
    """F [arms, numbers]: least squares, error on the left-out arm"""
    F=F.reshape(len(Y),-1); e=[]
    for i in range(len(Y)):
        m=np.arange(len(Y))!=i; e.append(Y[i]-F[i]@np.linalg.lstsq(F[m],Y[m],rcond=None)[0])
    co=np.linalg.lstsq(F,Y,rcond=None)[0]; return np.sqrt(np.mean(np.square(e))),np.sqrt(np.mean((Y-F@co)**2)),co,np.array(e)
rms=lambda e:np.sqrt(np.mean(np.square(e)))
Z={}                                                     # models with no free number: gain by arm
Z["M0 S1(1-r)"]=at(c*(1-r))
for n,w in W.items():
    w=w[:,None]; Z[f"M0 {n}(1-r)"]=at(w*(1-r)); Z[f"M1 nested ({n}-S1)(1-r)"]=at((w-c)*(1-r)); Z[f"M2 colinear {n}(1-t)-S1(1-t)^2"]=at(w*(1-t)-c*(1-t)**2); Z[f"M2' slope only {n}(1-t)"]=at(w*(1-t))
Z["M2 with b=R-TRUE (X)"]=at(GX[:,None]*(1-t)-(GX-TRUE)[:,None]*(1-t)**2); Z["S4 TRUE(1-r)"]=at(TRUE[:,None]*(1-r))
Z["S1 slope 2 s(1-t)-s(1-t)^2 = S1"]=at(c*(1-r)); Z["bits: sum |Mbit| (size only)"]=at(abs(db))
sat=np.where(r<1,np.minimum(fl(SL['R'])[:,None]*(1-r),np.maximum(TRUE,0)[:,None]),fl(SL['R'])[:,None]*(1-r)); Z["M5 R capped by TRUE on ups"]=at(sat)
print("F realised",dict(zip(ARMS,y["F"].round(4)))); print("\nNO FITTED NUMBER: predicted by arm; rms error on F as is; then one scale FITTED (leave one arm out), Spearman")
for n,v in Z.items():
    l,i,co,e=loo(v,y["F"]); lv=loo(v,y["V20"])[0]; print(f"{n:36}"+" ".join(f"{q:+.3f}" for q in v)+f" | as is {rms(y['F']-v):.4f} | one scale {co[0]:.2f} in {i:.4f} out {l:.4f} (V20 out {lv:.4f}) rho {spearmanr(v,y['F'])[0]:+.2f}")
base=rms(y["F"]-[y["F"][np.arange(6)!=i].mean() for i in range(6)]); print(f"reference: predict each arm by the mean of the others, out {base:.4f}; without X {rms([y['F'][:3].tolist()+y['F'][4:].tolist()][0]-np.array([np.delete(np.delete(y['F'],3),i).mean() for i in range(5)])):.4f}")
size=arr(lambda x:abs(s[I,x]-sh)); d=lambda x:np.sign(sh-s[I,x])*np.sqrt(abs(sh-s[I,x]))
def nb(x): v=d(x).reshape(28,3).sum(1); return np.array([(v[1:]*v[:-1]).sum()])
within=lambda x:np.array([((d(x).reshape(28,3).sum(1))**2-(d(x)**2).reshape(28,3).sum(1)).sum()])
allp=lambda x:np.array([d(x).sum()**2-(d(x)**2).sum()])
print("\nTWO OR MORE NUMBERS, all fitted on F"); 
for n,M in (("S1",c*(1-r)),("R",W["R"][:,None]*(1-r)),("REP",W["REP"][:,None]*(1-r)),("TRUE",TRUE[:,None]*(1-r))):
    G1=at(M); up=arr(lambda x:np.where(x>h,M[I,x],0)); dn=G1-up; kd=np.stack([arr(lambda x:np.where(KIND==q,M[I,x],0)) for q in range(3)],1); ea=arr(lambda x:np.where(BLK<7,M[I,x],0))
    for m,F in (("M0 one scale",G1),("M3 + size of the move",np.c_[G1,size]),("M4 share by kind (3)",kd),("M6 + neighbours in depth",np.c_[G1,arr(nb)]),("M6b + groups inside a block",np.c_[G1,arr(within)]),("M6c + all pairs",np.c_[G1,arr(allp)]),("M7 ups and downs",np.c_[up,dn]),("depth: 0-6, 7-27",np.c_[ea,G1-ea]),("+ constant",np.c_[G1,np.ones(6)])):
        l,i,co,e=loo(F,y["F"]); print(f"{n:5}{m:28} in {i:.4f} out {l:.4f}  numbers {np.round(co,2)}  worst left-out arm {ARMS[abs(e).argmax()]} {e[abs(e).argmax()]:+.3f}")
print("\nWITHOUT X (five improving arms): one scale, leave one out, F")
m=np.array(ARMS)!="X"
for n in ("M0 S1(1-r)","M0 R(1-r)","M0 L(1-r)","M0 REP(1-r)","M2 colinear R(1-t)-S1(1-t)^2","S4 TRUE(1-r)"): l,i,co,e=loo(Z[n][m],y["F"][m]); print(f"{n:34} scale {co[0]:.2f} in {i:.4f} out {l:.4f}")
print("\nTWO WITNESSES TOGETHER: TRUE(1-r) with its own scale 1, what is left over, and by depth of the isolated price")
q=y["F"]-Z["S4 TRUE(1-r)"]
for e in range(4): print(f"  S1 gain in blocks {7*e}-{7*e+6}",dict(zip(ARMS,arr(lambda x:np.where(np.minimum(BLK//7,3)==e,(c*(1-r))[I,x],0)).round(3))))
print("  left over",dict(zip(ARMS,q.round(3))))
