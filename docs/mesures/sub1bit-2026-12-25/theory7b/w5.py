"""rdel arm repaired: the groups outside 1 % are matched by bisection on the amplitude, then the joints again"""
import sys; sys.argv=["w2.py"]
from w2 import *
z=np.load(OUT/"w2_rdel.npz"); a,KA,KB=z["a"].copy(),z["KA"].copy(),z["KB"].copy(); X={**{k:v for k,v in D.items() if k%2==0},**rdel()}; load(X)
for k in ML:
    if abs(KA[k]/sA[k]-1)<=.01: continue
    lo,hi=0.,1.5*a[k]
    for _ in range(11):
        t=(lo+hi)/2; setg(X,k,t); x=A.single(k)[0]
        if x<sA[k]: lo=t
        else: hi=t
        if abs(x/sA[k]-1)<.005: break
    a[k],KA[k],KB[k]=t,x,B.single(k)[0]; say("group",k,"amp",t,"ratio",x/sA[k])
for k in range(N): setg(X,k,a[k])
ja,jb=A.joint(),B.joint(); ml=set(ML); say(f"rdel repaired: min {(KA/sA).min():.3f} max {(KA/sA).max():.3f} S_A {KA.sum():.4f} S_B {KB.sum():.4f} joint A {ja[0]:.4f} B {jb[0]:.4f} mlp only A {A.joint(ml)[0]:.4f} B {B.joint(ml)[0]:.4f} S_B mlp {KB[ML].sum():.4f}")
