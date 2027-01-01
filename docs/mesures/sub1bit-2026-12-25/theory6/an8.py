import numpy as np,glob,sys
sp=lambda a,b:round(float(np.corrcoef(np.argsort(np.argsort(a)),np.argsort(np.argsort(b)))[0,1]),2)
for w in sys.argv[1:]:
    A=np.concatenate([np.load(p) for p in sorted(glob.glob(f"split_{w}_?.npy"))]); g=lambda t,c:A[A[:,1]==t][np.argsort(A[A[:,1]==t][:,0])][:,c]
    c=g(0,4)/g(3,4); t=np.load(f"tok_{w}.npy")[:,1]; tau=g(0,2); print(w,"spearman(c,token share)",sp(c,t),"attn",sp(c[::2],t[::2]),"mlp",sp(c[1::2],t[1::2]),"| (tau,token share)",sp(tau,t),"| lambda per KL vs token share",sp(g(0,5)/g(0,4),t),"vs tau",sp(g(0,5)/g(0,4),tau))
