# toy R again: expectation over 200 draws of the rotations of the trace (theorem 2 is about the mean), and the singles' L by the exact second derivative
from toyR import *
rng=200
for d_ in (16,64):
  for tot in (0.4,0.8,1.2):
    eps=math.sqrt(tot/G); J_=[];P_=[];X_=[]
    for r in range(rng):
      M=np.eye(d_);c=1.;c1=[]
      for i in range(G):
        A=np.random.randn(d_,d_);A=(A-A.T)/math.sqrt(2*d_);R=expm(eps*A);M=R@M;c1.append(np.trace(R)/d_)
      J_.append(np.trace(M)/d_);P_.append(np.mean(c1))
    c=np.mean(P_); print(d_,tot,'mean cos joint %.4f (se %.4f; sd of one draw %.4f)  prod of mean cos %.4f'%(np.mean(J_),np.std(J_)/rng**.5,np.std(J_),c**G))
