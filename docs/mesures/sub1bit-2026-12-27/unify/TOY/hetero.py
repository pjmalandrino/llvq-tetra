"""post hoc: spread of c and r2 over the ten deciles of a inside a group; error energy made by one constant c, r2 a group"""
import numpy as np,os
p=os.path.expanduser("~/llvq-sub1bit-runs/synth2/d/mem_")
for f in "T_rtn2 T_rtn3 T_rtn4 T_gptqh8 T_neurons T_gaus".split():
    z=np.load(p+f+".npz"); B=z["bins"]; o=B[(B[:,1]==0)&(B[:,2]==1)]
    for m,n in ((1,"MLP"),(0,"att")):
        q=o[o[:,0]%2==m]; ks=np.unique(q[:,0]); X=np.stack([q[q[:,0]==k][:,3:] for k in ks])
        print(f"{f:9s}{n} a deciles 1,5,10: {np.median(X[:,[0,4,9],0],0).round(2)} c {np.median(X[:,[0,4,9],1],0).round(2)} r2 {np.median(X[:,[0,4,9],2],0).round(2)} sd c {np.median(X[:,:,1].std(1)):.3f} sd ln r2 {np.median(np.log(X[:,:,2]).std(1)):.3f}")
