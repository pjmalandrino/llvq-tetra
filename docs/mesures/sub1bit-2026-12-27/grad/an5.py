import torch,numpy as np
R=torch.load("profile.pt",weights_only=False); rk=lambda a:np.argsort(np.argsort(a))
for z,n in((1,"MLP"),(0,"ATT")):
  for e in("r3","act"):
    M={a:np.array([-r["slope"][e]["even"]/r["t"] for r in R if r["arm"]==a and r["k"]%2==z]) for a in("all","mlp","att","early","rand")}
    for a,x in M.items(): y=M["all"]; ok=(x>0)&(y>0); print(n,e,a,"A med %.2f neg slope %d/%d | spearman with all %.2f, median |ln ratio| %.2f, median ratio %.2f"%(np.median(x),(x>0).sum(),len(x),np.corrcoef(rk(x),rk(y))[0,1],np.median(abs(np.log(x[ok]/y[ok]))),np.median(x/y)),"t med %.3f"%np.median([r["t"] for r in R if r["arm"]==a and r["k"]%2==z]))
