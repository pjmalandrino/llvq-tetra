import torch,numpy as np
R=torch.load("mirror.pt",weights_only=False); md=lambda x:float(np.median(x)); arms=list(dict.fromkeys(r["arm"] for r in R))
for z,n in((1,"MLP"),(0,"ATT")):
  for e in("r3","g3","white","act"):
    print("=====",n,"energy read:",e)
    for a in arms:
      Q=[r for r in R if r["arm"]==a and r["k"]%2==z]; g=lambda x:np.array([r["slope"][e][x] for r in Q]); t=np.array([r["t"] for r in Q]); tot=g("d").sum()
      print(f"{a:4s} t {md(t):.3f} | slope med d {md(g('d')):+.3f} mir {md(g('mir')):+.3f} even {md(g('even')):+.3f} odd {md(g('odd')):+.3f} | neg d {(g('d')<0).sum()} mir {(g('mir')<0).sum()} even {(g('even')<0).sum()} odd {(g('odd')<0).sum()} | even/t med {md(g('even')/t):+.2f} | share of sum: even {g('even').sum()/tot:+.2f}; of even: C {g('C').sum()/g('even').sum():+.2f} I {g('I').sum()/g('even').sum():+.2f} O {g('O').sum()/g('even').sum():+.2f} att {g('att').sum()/g('even').sum():+.2f}")
print("norm shares |x|^2/|d|^2"); 
for a in arms: print(a,{x:round(md([r["norm"][x] for r in R if r["arm"]==a]),3) for x in("mir","even","odd","C","I","O","att")})
for a in("r3","g3"):
  r=[r for r in R if r["arm"]==a][-1]; print(a,"clean-write coefficients in d_e at the last group (embed, then att/mlp)",np.round(r["coef"],2)); print(" energies of the writes",np.round(r["gcoef"]/r["gcoef"].sum(),3))
