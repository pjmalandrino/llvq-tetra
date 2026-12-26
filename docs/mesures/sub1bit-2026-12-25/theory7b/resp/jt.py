"""The full raw joints. usage: jt.py q|p"""
from blib import *
w=sys.argv[1]; b=Bench(w); N=b.N; ML=list(range(1,N,2)); AT=list(range(2,N,2)); r=dict(np.load(O/f"s1_{w}.npz")); b.load(AT+[0],"x"); out={}
for kind in ("neurons","product","rdel","gaus","rdelr","gausr","mirror"):
    b.load(ML,kind); a=r["a_"+kind]; S=r["at"][1:].sum()+r["K_"+kind].sum(); 
    for nm,sel,t in (("all",AT+ML,1.),("mlp",ML,1.)): 
        b.amp=a*t; b.amp[AT]=t; j=b.joint(set(sel)); out[f"{kind}_{nm}"]=j; say(kind,nm,"joint",round(j,4),"over S'" ,round(j/(S if nm!="mlp" else r["K_"+kind].sum()),4))
    np.savez(O/f"jt_{w}.npz",**out)
