import torch,numpy as np,sys
md=lambda x:float(np.median(x)); rk=lambda a:np.argsort(np.argsort(a)); sp=lambda a,b:float(np.corrcoef(rk(a),rk(b))[0,1])
M={c:torch.load(f"m_{c}.pt",weights_only=False) for c in sys.argv[1:]}
for c,A in M.items():
  print("=====",c,"max closure of transported split %.1e"%max(r["closure"] for r in A),"| g.h: max cosine %.1e, max |slope along h| %.1e"%(max(r[c]["gh"] for r in A),max(abs(r[c]["gh_slope"]) for r in A)),"| eps of norm / mean square, max over groups %.1e"%max(r[c]["epsnorm"] for r in A))
  for z,n in((1,"MLP"),(0,"ATT")):
    R=[r for r in A if r["k"]%2==z]; o=c; t=np.array([r["t_med"] for r in R]); print("---",n,"t med %.3f"%md(t),"R2 of d from h %.2f"%md([r["R_d_from_h"] for r in R]))
    for v,g in(("raw","raw"),("res","res_g"),("fix","fix")):
      sl=np.array([r[o][g]["d"] for r in R]); out=[]
      for s in(.1,.25):
        fd=np.array([(r[o]["fd"]["d",s,v][1]-r[o]["fd"]["-d",s,v][1])/2 for r in R]); out.append("s=%.2f odd r2 %+.4f / pred %+.4f, slope fit %.3f, med ratio %.3f"%(s,md(fd),md(s*sl),float(fd@sl/(sl@sl)/s),md(fd/(s*sl))))
      print(v,"slope med %+.3f neg %d/27 |"%(md(sl),(sl<0).sum())," | ".join(out),"| r2-1 at .25 d,-d,oth,-oth,iso",*["%+.3f"%md([r[o]["fd"][x,.25,v][1]-1 for r in R]) for x in("d","-d","other","-other","iso")],"| s=1 d,iso %+.3f %+.3f"%tuple(md([r[o]["fd"][x,1.,v][1]-1 for r in R]) for x in("d","iso")))
    for ec in("r3","g3","tw"): s_=np.array([r[ec]["raw"]["d"] for r in R]); f_=np.array([r[ec]["fix"]["d"] for r in R]); print("  error",ec,"under d of",c,": raw slope med %+.3f neg %d; fixed-map slope %+.3f neg %d"%(md(s_),(s_<0).sum(),md(f_),(f_<0).sum()))
    for who,g in((o,"raw"),(o,"res_g")):
      tot=sum(r[who][g]["d"] for r in R); print("  shares of summed slope",g,{x:round(sum(r[who][g][x] for r in R)/tot,2) for x in("h","A_T","B_T","A_D","B_D","H","mean","rest","other","iso")})
    print("  norm shares",{x:round(md([r["norm"][x] for r in R]),3) for x in("h","A_T","B_T","A_D","B_D","H","mean","rest")})
    tk=[r[o]["tok"] for r in R]; print("  tokens with g.d<0: %.2f; share of slope from the top 1%% of tokens by energy %.2f"%(md([(x[1]<0).mean() for x in tk]),md([x[1][np.argsort(-x[0])[:len(x[0])//100]].sum()/x[1].sum() for x in tk])))
