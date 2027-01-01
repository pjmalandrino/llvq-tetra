"""g3 (GPTQ) with calibration and reading windows of 1,024 tokens: does the attention exception of the bench come back? d split into the part common to all tokens (mean of d/|h| over 12 other windows) and the token's own part."""
import glib; 
from glib import *
C=torch.load("coders1k.pt"); X=XX[:20]; MS=slice(0,8); S=lambda x:float(x[:,1:].double().sum()); h=W["model.embed_tokens.weight"][X].clone(); d={c:torch.zeros_like(h) for c in("g3","r3")}; rows=[]
with torch.no_grad():
  for k in range(2*NB):
    w0=[W[n] for n in names(k)]; q=h.norm(dim=-1,keepdim=True); g=FB(k,h,w0,4)
    for c in d:
      w1=C[k][c] if k else w0
      if k>1:
        x0=h[MS]; Gt=0; E=0; dM=d[c][MS]; mu=(d[c]/q)[8:,1:].mean((0,1)); cm=mu*q[MS]; cm[:,0]=0; r={}
        for nm in("raw","act"):
          tot=0; a=b=0
          for i in range(0,8,2):
            with torch.enable_grad():
              x=x0[i:i+2].clone().requires_grad_(); tap=[]; 
              if nm=="raw": y=F(k,x,w1)-F(k,x,w0)
              else: F(k,x,w0,tap); y=tap[1]
              l=.5*(y/q[i:i+2])[:,1:].square().sum(); G,=torch.autograd.grad(l,x)
            tot+=float(l); a+=S(G*dM[i:i+2]); b+=S(G*cm[i:i+2])
          r[nm]=(a/tot,b/tot)
        rows.append((k,c,r,float(((dM/q[MS])[:,1:].square().sum(-1)).median())))
      d[c]=d[c]+FB(k,h+d[c],w1,4)-g; d[c][:,0]=0
    h=h+g
torch.save(rows,"attn1k.pt"); md=lambda x:float(np.median(x))
for z,n in((1,"MLP"),(0,"ATT")):
  for c in d:
    Q=[r for r in rows if r[1]==c and r[0]%2==z]
    for nm in("raw","act"): a,b=(np.array([r[2][nm][i] for r in Q]) for i in(0,1)); print(n,c,nm,"t med %.3f slope %+.3f neg %d | common part %+.3f neg %d | token part %+.3f neg %d"%(md([r[3] for r in Q]),md(a),(a<0).sum(),md(b),(b<0).sum(),md(a-b),(a-b<0).sum()))
