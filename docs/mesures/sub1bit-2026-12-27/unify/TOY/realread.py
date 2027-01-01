import numpy as np,sys
N="real minus shuf mshuf perp iso".split()
for b in sys.argv[1:]:
    R=np.load(f"TOY/real_b{b}.npy"); print("bits",b)
    for z,nm in ((1,"MLP"),(0,"attention")):
        for v in range(6):
            for s in (.25,.5,1.):
                q=R[(R[:,0]%2==z)&(R[:,1]==v)&(R[:,2]==s)]
                if len(q): p=-np.log(np.clip(q[:,5],1e-3,None))/np.log1p(q[:,3]); print(f"{nm:9s} {N[v]:6s} s {s:4} t {np.median(q[:,3]):.4f} al {np.median(q[:,4]):+.3f} c {np.median(q[:,5]):.3f} r2 {np.median(q[:,6]):.3f} I2 {np.median(1+q[:,6]-2*q[:,5]):.3f} gg' {np.median(q[:,7]):.3f} |g'|2 {np.median(q[:,8]):.3f} p {np.median(p):.2f}")
