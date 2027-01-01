import numpy as np,glob,sys
sp=lambda a,b:np.corrcoef(np.argsort(np.argsort(a)),np.argsort(np.argsort(b)))[0,1]
for w in sys.argv[1:]:
    A=np.concatenate([np.load(p) for p in sorted(glob.glob(f"split_{w}_?.npy"))]); g=lambda t,c:A[A[:,1]==t][np.argsort(A[A[:,1]==t][:,0])][:,c]
    k=g(0,0); c=g(0,4)/g(3,4); r=g(0,3)/g(3,3); print(w,"relative site energy real/moved median %.2f; c raw %.2f, c at equal RELATIVE energy %.2f; end energy real/moved %.2f, flip/moved %.2f"%(np.median(r),np.median(c),np.median(c/r),np.median(g(0,8)/g(3,8)),np.median(g(1,8)/g(3,8))))
    for b,nm in ((0,"first quarter"),(1,""),(2,""),(3,"last quarter")): q=(k*4//(k.max()+1))==b; print("   depth quarter",b,"c %.2f alpha+1 %.2f beta %.2f"%(np.median(c[q]),np.median((g(1,4)/g(3,4))[q]),np.median(((g(0,4)-g(1,4))/g(3,4))[q])),"sum KL %.2f"%g(0,4)[q].sum())
