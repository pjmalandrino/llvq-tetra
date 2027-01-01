import re,sys,numpy as np
from math import log
for b in ("0.75","1.5"):
    try: x=re.findall(r"perplexity ([\d.]+) -> ([\d.]+) on 20 windows \(FP ([\d.]+)",open(f"../Z0G_Pleias-350m-Preview_b{b}_g512/log.txt").read())[-1]
    except Exception: continue
    a,c,f=map(float,x); Z,F=log(a/f),log(c/f); P=Z*(.755-.094*log(Z)); fs=[Z/(1.12+.18*Z),P,.754*Z**.878,.837*Z-.077*Z*Z,2.871*log(1+.304*Z),.65*Z+.291*Z*np.exp(-Z)]
    print(b,f"Z0 {Z:.4f} final {F:.4f} ratio {F/Z:.4f} | P1 {P:.4f} miss {100*(F/P-1):+.1f}% | MM {fs[0]:.4f} {100*(F/fs[0]-1):+.1f}% | 0.75Z {100*(F/(.75*Z)-1):+.1f}% 0.72Z {100*(F/(.72*Z)-1):+.1f}% | spread of six forms {100*(max(fs)/min(fs)-1):.1f}%")
