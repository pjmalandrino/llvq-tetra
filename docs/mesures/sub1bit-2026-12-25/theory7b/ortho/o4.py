"""usage: o1.py q|p|s full|short"""
from olib import *
w,md=sys.argv[1:3]; b=Arms(w); b.tag="o4"; b.res={}; say("start")
mix=lambda A,B,d:[{**x,"down":(1-d)*x["down"]+d*y["down"]} for x,y in zip(A,B)]
for nm,raw,ref in (("del","rdel","rdelr"),("noise","gaus5","gausr")):
    A,B=b.weights(raw),b.weights(ref); a=None
    if nm=="del": a=np.load(O/f"s1_{w}.npz")["a_rdel"]
    first=a
    for d in ((0,.25,.5,.75,1.,1.5) if md=="full" else (0,.5,1.,1.5)):
        a=b.run(f"{nm}_d{d}",mix(A,B,d),a); first=a if d==0 else first
    for mode in ("group","row"): C,be=b.scale(A,mode); b.run(f"{nm}_{mode}",C,first,extra="beta %.2f"%np.median(be))
A=b.weights("neurons") if md=="short" else None
for f in ((.8,1.2) if md=="short" else ()): b.run(f"neu_x{f}",[{**x,"down":x["down"]*f} for x in A],np.full(b.N,.9))
if md=="full":
    A=b.weights("neurons"); a=None
    for f in (1.,.9,.8,1.1,1.2): a2=b.run(f"neu_x{f}",[{**x,"down":x["down"]*f} for x in A],None if f==1 else np.full(b.N,.9))
    for c in ("neurons","product"):
        A=b.weights(c); b.run(c+"_shipped",A,match=False)
        for mode in ("group","row"): C,be=b.scale(A,mode); b.run(f"{c}_{mode}",C,match=False,extra="beta %.3f"%np.median(be))
