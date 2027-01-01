"""Repair as an optimal linear filter, ORIGINAL model only: state mu + a((1-l) w + s n); best a. Error energy goes from 2l to 1-(1-l)^2 at a = 1-l (isotropic)."""
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory")
from common import *
import common, carto_any as cy
w_=sys.argv[1]; T=1024
sid,rev={"q":(ID,REV),"s":("HuggingFaceTB/SmolLM2-360M","f8027fd0eaeea54caa13c31d31b9fdc459c38b49"),"b":("Qwen/Qwen3-1.7B-Base","ea980cb0a6c2ae4b936e82123acc929f1cec04c1")}[w_]
common.ID,common.REV=sid,rev; m=cy.load_model(sid,rev); V=m.embed_tokens.weight.T; P=pe(m,T); X=torch.stack([wins(T,3,3)[i] for i in (0,1,3,4)]); h=m.embed_tokens(X)
for b in m.layers: h=b(h,attention_mask=None,position_embeddings=P)
u=m.norm(h)[:,5:T-1:8].reshape(-1,h.shape[-1]); mu=u.mean(0); w=u-mu; la=(u@V).log_softmax(-1); p=la.exp(); kl=lambda x:float((p*(la-(x@V).log_softmax(-1))).sum(-1).mean())
g=torch.Generator().manual_seed(0); z=torch.randn(w.shape,generator=g)*(w.square().sum(-1).mean()/w.shape[1]).sqrt()
for l in (.1,.2,.3,.35,.45,.55,.65):
    s=(1-(1-l)**2)**.5; r=[(kl(mu+a*((1-l)*w+s*z)),a) for a in (.4,.5,.6,.7,.8,.9,1.,1.1)]; print(w_,"lam",l,"no filter",round(r[6][0],3),"best",round(min(r)[0],3),"at a",min(r)[1],"ratio",round(min(r)[0]/r[6][0],3),"| at a = 1-l",round(kl(mu+(1-l)*((1-l)*w+s*z))/r[6][0],3),"| energy ratio",round(1-l/2,3))
