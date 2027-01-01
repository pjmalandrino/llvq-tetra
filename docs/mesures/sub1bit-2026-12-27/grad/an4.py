import torch,numpy as np
from an3 import R,md
from an1 import sp
for a in("r3","g3"):
  for z,ns in((1,("gate","up")),(0,("q","k","v"))):
    Q=[r for r in R if r["arm"]==a and r["k"]%2==z]; act=np.array([r["slope"]["act"]["d"] for r in Q])
    for n in ns: s=np.array([r["slope"]["W_"+n]["d"] for r in Q]); e=np.array([r["slope"]["W_"+n]["even"] for r in Q]); print("d of",a,"signal metric of",n,"slope d %+.3f neg %d/27, even share of sum %.2f, spearman with activity %.2f"%(md(s),(s<0).sum(),e.sum()/s.sum(),sp(s,act)))
