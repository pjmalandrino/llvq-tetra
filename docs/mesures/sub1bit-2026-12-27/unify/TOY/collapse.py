"""post hoc, saved arrays of synth2: is the direction-dependence of the memory carried by the energy loss, and is I2/t common?"""
import numpy as np,os
p=os.path.expanduser("~/llvq-sub1bit-runs/synth2/d/mem_"); ds=["own","common","iso"]
for f in "T_rtn2 T_rtn3 T_rtn4 T_gptqh8 T_gaus T_neurons T_product T_mirror G_rtn3 G_rtn4".split():
    R=np.load(p+f+".npz")["rows"]
    for z,n in ((1,"MLP"),(0,"att")):
        for dd,s in ((0,.25),(0,.5),(0,1.),(1,.5),(1,1.),(2,1.)):
            q=R[(R[:,0]%2==z)&(R[:,1]==dd)&(R[:,2]==s)&(R[:,0]>1)]
            if not len(q): continue
            t,c,r=q[:,14],q[:,6],q[:,8]; I=1+r-2*c
            print(f"{f:10s}{n} {ds[dd]:6s} {s:4} t {np.median(t):.4f} (1-c)/t {np.median((1-c)/t):6.2f} I2/2t {np.median(I/2/t):6.2f} loss/2t {np.median((1-r)/2/t):6.2f}  I2/ln(1+t) {np.median(I/np.log1p(t)):.2f}")
