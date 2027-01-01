import numpy as np
from pathlib import Path
S=Path("/Users/pjmalandrino/llvq-sub1bit-runs/synth2/d")
for n in ("R_rtn3","G_rtn2","G_rtn3","G_rtn4","T_rtn3"):
    M=np.load(S/f"mem_{n}.npz")["rows"]
    for o,nm in ((0,"attn"),(1,"MLP")):
        for d,s in ((0,1.),(0,.25),(1,1.),(2,1.)):
            m=M[(M[:,0]%2==o)&(M[:,1]==d)&(M[:,2]==s)]
            if len(m): print(n,nm,"disp",d,"x",s,"c med",np.median(m[:,5]).round(3),"max",m[:,5].max().round(2),"lam-free med",np.median(m[:,7]).round(3),"rms",np.sqrt(((m[:,5]-m[:,7])**2).mean()).round(3),"bias",(m[:,5]-m[:,7]).mean().round(3),"t med",np.median(m[:,14]).round(3))
v3=np.array([2.2,9.8,13.0,11.2]); 
for k,x in dict(S=[59.7,75.5,60.4,52.9],K0=[3.2,19.4,33.2,.2],v1=[29.6,12.2,34.4,2.4],F=[4.4,20.5,9.9,9.4],train32=[2.0,3.7,7.9,8.9]).items():
    d=np.array(x)-v3; print("ordinary: rival minus v3, mean",d.mean().round(1),"se over 4 arms",(d.std(ddof=1)/2).round(1),d.round(1))
# v1 minus v3 by model on frozen cells
c=dict(q=[(3,9),(3,3),(6,0),(4,7),(10,2),(44,7)],p=[(11,0),(4,3),(6,1)],D=[(16,11.3),(7.6,.8),(8.4,6.5),(13.8,9.7),(7.7,5.4),(5.1,6),(36,2.2)],T=[(29.6,2.2),(12.2,9.8),(34.4,13),(2.4,11.2)],G=[(5.8,4.8),(6.8,11.4),(2.7,3.9),(22.3,12.7)])
m={k:round(float(np.mean([a-b for a,b in v])),1) for k,v in c.items()}; x=np.array(list(m.values())); print("v1 err minus v3 err by model block",m,"mean",x.mean().round(1),"se",(x.std(ddof=1)/5**.5).round(1)); print("same, medians",{k:round(float(np.median([a-b for a,b in v])),1) for k,v in c.items()})
