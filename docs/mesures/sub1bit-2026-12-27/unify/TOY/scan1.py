import csv,numpy as np,collections as C,os
R=[r for r in csv.DictReader(open(os.path.expanduser("~/llvq-sub1bit-runs/synth2/memory.csv")))]
print(C.Counter((r["network"],r["quantizer"],r["displacement"],r["scale"]) for r in R if r["network"]=="T").most_common(80))
f=lambda x: float(x) if x not in("",None) else np.nan
for net,q in [("T","rtn2"),("T","rtn3"),("T","rtn4"),("T","gptqh8"),("T","gaus"),("T","neurons"),("G","rtn4")]:
  for kind in "AM":
    for disp in sorted({r["displacement"] for r in R}):
      for s in ["0.25","0.5","1.0","2.0","4.0"]:
        v=[(f(r["turn_t_median_d2_over_h2"]),f(r["c_measured"]),f(r["energy_ratio"]),f(r["a_median"]),f(r["c_lamfree"])) for r in R if r["network"]==net and r["quantizer"]==q and r["group"][0]==kind and r["displacement"]==disp and r["scale"]==s]
        if v: m=np.nanmedian(np.array(v),0); print(net,q,kind,disp,s,len(v),"t %.3f c %.3f r2 %.3f a %.3f cF %.3f"%tuple(m))
