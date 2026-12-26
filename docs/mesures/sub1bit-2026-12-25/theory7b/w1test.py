"""quick gate of w1's functions before the long run"""
from w1 import *
A=Set(XA[:1]); D=groups(sorted(SPL[w].glob("*.coded.safetensors"))); load(D); s0=[]
for k in (0,1,18,19,54): 
    for a in (1.,-1.,.5): setg(D,k,a); s0.append((k,a,round(A.single(k)[0],5)))
    setg(D,k,1.)
print(s0,"r_ref window 0",np.load("w1_ref.npz")["wA"][[0,1,18,19,54],0].round(5)); print("joint +",A.joint()[0])
for k in range(N): setg(D,k,1.0000001)
print("joint via mixed path",A.joint()[0])
