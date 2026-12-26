import numpy as np
from scipy.stats import spearmanr
d=np.load("w4.npz"); r=d["rows"]; R=slice(2,14); I=range(2,16)
for c,n in ((0,"frozen A"),(1,"frozen B"),(2,"w1 A"),(3,"w1 B")): x=r[R,c]; print(n,"ref",r[0,c].round(3),"allminus",r[1,c].round(3),"random mean",x.mean().round(3),"sd/mean",(x.std(ddof=1)/x.mean()).round(3),"min max",x.min().round(3),x.max().round(3),"spearman quad",spearmanr(r[I,4],r[I,c])[0].round(3), "over 12 random",spearmanr(r[R,4],r[R,c])[0].round(3))
print("F1 ratio A",r[0,0]/r[0,2],"B",r[0,1]/r[0,3]," F2",)
f=r[0,0]/r[0,2]; print("floor",(f-1)/(f+1))
