import json,sys,os,numpy as np
from scipy.stats import spearmanr
r=json.load(open("res_q_o1.json")); g=lambda n:r[n]["k"]; ds=("0","0.25","0.5","0.75","1.0"); P=[f"{k}_d{d}" for k in("del","noise") for d in ds]
print("D1 spearman |c1|, ten points",spearmanr([r[p]["ac1"] for p in P],[g(p) for p in P])[0].round(3),"del alone",spearmanr([r[p]["ac1"] for p in P[:5]],[g(p) for p in P[:5]])[0].round(2),"noise",spearmanr([r[p]["ac1"] for p in P[5:]],[g(p) for p in P[5:]])[0].round(2))
M=[n for n in r if "shipped" not in n and not n.startswith(("neurons_","product_"))]; print("all",len(M),"matched arms: spearman |c1|",spearmanr([r[n]["ac1"] for n in M],[g(n) for n in M])[0].round(3),"e2",spearmanr([r[n]["e2"] for n in M],[g(n) for n in M])[0].round(3))
for k in("del","noise"):
    G=g(k+"_d0")-g(k+"_d1.0"); print(k,"refit gain",round(G,4),"share group",round((g(k+"_d0")-g(k+"_group"))/G,3),"row",round((g(k+"_d0")-g(k+"_row"))/G,3),"d1.5 over d1",round(g(k+"_d1.5")/g(k+"_d1.0")-1,3),"d.5 over d0",round(g(k+"_d0.5")/g(k+"_d0")-1,3))
