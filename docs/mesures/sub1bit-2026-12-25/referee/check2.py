"""Referee: verdicts of frozen lines recomputed from existing files. stdout -> check2.log"""
import csv,glob,sys
from math import log,exp
from pathlib import Path
R=Path.home()/"llvq-sub1bit-runs"; sys.path.insert(0,str(R/"theory2")); from maps import rd,g
one=lambda m,d:glob.glob(str(R/f"cuda_port/maps/{m}/{d}/**/map.csv"),recursive=True)[0]
a,f=rd(one("smol","full")),rd(one("smol","first"))
print("SmolLM2 map, prediction 3 second clause: block 3, a container as is > 0.1 nat AND > 3 x restored")
for L in range(4): print(L,{c:(round(a[L,"mlp",c,"coded"],4),round(f.get((L,"mlp",c,"coded"),float("nan")),4)) for (l,gr,c,k) in a if l==L and gr=="mlp" and k=="coded"})
la,lf=rd(one("llama","full")),rd(one("llama","first")); m,t=g(la,lf,16); S=m.sum()+t.sum(); A0=t[0]
T=log(45.38/9.307); Y=log(26.77/9.307); Z=log(37.40/9.307)
print(f"Llama S {S:.3f} mlp {m.sum():.3f} attn {t.sum():.3f} A0 {A0:.3f}; Z0 {Z:.3f} block stage {T:.3f} final {Y:.3f}")
for n,p,x in (("theory2 law A block stage",1.034*m.sum()+.323*t.sum(),T),("theory2 law B block stage",.863*(S-A0)+.177*A0,T),("theory PREDICT-3 line 2, final from block stage",.755*T**.882,Y),("post hoc, final from Z0",.755*Z**.882,Y)): print(f"{n}: predicted {p:.3f} measured {x:.3f} -> {p/x-1:+.1%}")
e=lambda p:log(p/11.81764)
i=log(.99988/.7499)/log(1.4997/.7499); p=exp(log(e(33.5662))+(log(e(19.3316))-log(e(33.5662)))*i)
print(f"q06-v2 at 1.0 b/w: plain log-log interpolation in the RATE between 0.75 and 1.5 gives {p:.3f} (frozen band 0.736 to 0.836, law 0.786, measured {e(26.4697):.3f})")
print("zero-step route against 56-step route, excess: 0.6B %.3f / %.3f = %.3f"%(e(27.717936),e(26.4697),e(27.717936)/e(26.4697)))
print("test headline: excess ours %.3f ShamAN-Q %.3f NanoQuant %.3f"%tuple(log(x/12.66) for x in (26.19,22.96,27.56)))
