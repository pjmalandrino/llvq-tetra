import json,numpy as np
from scipy.stats import spearmanr
B=[("del_d0.5","del_d0",-8,-22),("del_d1.5","del_d1.0",25,2),("noise_d0.5","noise_d0",-6,-22),("noise_d1.5","noise_d1.0",30,5),("del_group","del_d0",2,-6),("del_row","del_d0",0,-10),("noise_group","noise_d0",2,-12),("noise_row","noise_d0",0,-16),("neu_x1.2","neu",5,-5),("neu_x0.8","neu",16,2)]
ok=0;t=0
for w,neu in (("p",1.6425/1.1748),("s",1.9362/1.7646)):
    r=json.load(open(f"res_{w}_o4.json")); k={n:v["k"] for n,v in r.items()}; k["neu"]=neu
    print(w," ".join(f"{n}={v:.3f}({r[n]['c1']:+.2f})" if n in r else f"{n}={v:.3f}" for n,v in k.items()))
    for a,b,hi,lo in B:
        if a in k and b in k: x=100*(k[a]/k[b]-1); h=lo<=x<=hi; ok+=h;t+=1; print(f"   {a:11s} over {b:9s} {x:+.1f} % band {lo} to {hi}", "IN" if h else "OUT")
    for q in("del","noise"):
        if q+"_row" in k: G=k[q+"_d0"]-k[q+"_d1.0"]; print("   share of refit",q,"group",round((k[q+"_d0"]-k[q+"_group"])/G,2),"row",round((k[q+"_d0"]-k[q+"_row"])/G,2))
    print("   spearman e2",spearmanr([v["e2"] for v in r.values()],[v["k"] for v in r.values()])[0].round(3),"|c1|",spearmanr([v["ac1"] for v in r.values()],[v["k"] for v in r.values()])[0].round(3),len(r))
print("in band",ok,"of",t)
