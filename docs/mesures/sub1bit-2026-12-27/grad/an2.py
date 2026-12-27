import torch,numpy as np,sys
from an1 import md,sp,M
for c,A in M.items():
  for z,n in((1,"MLP"),(0,"ATT")):
    R=[r for r in A if r["k"]%2==z]; print("=====",c,n); js=(0,1) if z else (0,1,2); nm=("gate","up") if z else ("q","k","v")
    tr=np.array([r[c]["raw"]["d"] for r in R]); trf=np.array([r[c]["res_g"]["d"] for r in R])
    for e in("r3","g3","tw"):
      for j in js:
        S=[r[e]["S"][j] for r in R]; s=np.array([x["d"] for x in S]); T=np.array([r[e]["raw"]["d"] for r in R])
        print(e,nm[j],"S slope d %+.3f neg %d other %+.3f iso %+.3f"%(md(s),(s<0).sum(),md([x["other"] for x in S]),md([x["iso"] for x in S])),"| fd odd/.25 %+.3f"%md([(x["fd","d",.25]-x["fd","-d",.25])/.5 for x in S]),"| sbar/s_h %.2f"%md([x["ratio"] for x in S]),"iso s=1 meas %+.3f formula %+.3f"%(md([x["fd","iso",1.] for x in S]),md([r["t_mean"]/(1+r["t_mean"])*(x["ratio"]-1) for x,r in zip(S,R)])),"| spearman with group slope %.2f, cos(G) %.2f"%(sp(s,T),md([x["cosG"] for x in S])),"| alone: share of energy %.2f odd slope %+.3f"%(md([x["alone"][0] for x in S]),md([(x["alone"][1]-x["alone"][2])/.5 for x in S])))
      print(e,"last matrix: share %.2f odd slope %+.3f"%(md([r[e]["last"][0] for r in R]),md([(r[e]["last"][1]-r[e]["last"][2])/.5 for r in R])))
      T=np.array([r[e]["raw"]["d"] for r in R])
      for q in("white","act"): s=np.array([r[q]["d"] for r in R]); print("  clean energy",q,"slope %+.3f neg %d; spearman with group %.2f; slope fit through 0 %.2f"%(md(s),(s<0).sum(),sp(s,T),(s@T)/(s@s)))
    for q in("white","act"): tot=sum(r[q]["d"] for r in R); print(" shares",q,{x:round(sum(r[q][x] for r in R)/tot,2) for x in("h","A_T","B_T","A_D","B_D","H","mean","rest","other","iso")})
