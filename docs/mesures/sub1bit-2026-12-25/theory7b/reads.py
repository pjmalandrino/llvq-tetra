"""map-side numbers for T3: range of the quadratic joint at the 0.6B's map"""
import numpy as np
r=np.load("w1_ref.npz")
for k in ("sA","sB"): s=r[k]; q=np.sqrt(s); S=s.sum(); T2=q.sum()**2; print(k,"S",S,"(sum sqrt)^2",T2,"lower",max(0,2*q.max()-q.sum())**2,"cos needed for joint/S=1.3:",.3*S/(T2-S),"effective G (sum s)^2/sum s^2",S*S/(s*s).sum())
