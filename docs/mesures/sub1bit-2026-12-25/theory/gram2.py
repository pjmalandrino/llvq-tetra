import numpy as np
z=np.load("gram.npz"); G=z["G"]; n=56; a=np.arange(0,n,2); b=a+1
f=lambda i,j:(.5*G[np.ix_(i,j)].sum())
print("mlp: half trace",.5*np.trace(G[np.ix_(a,a)]),"half sum",f(a,a)); print("attn: half trace",.5*np.trace(G[np.ix_(b,b)]),"half sum",f(b,b)); print("cross",2*f(a,b))
no0=np.arange(2,n); print("without block 0: trace",.5*np.trace(G[np.ix_(no0,no0)]),"sum",f(no0,no0))
w=np.linalg.eigvalsh(G); print("top eigen share",w[-3:]/w.sum())
