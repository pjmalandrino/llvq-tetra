"""Phi(lambda): KL when the context part w of the final normalised state is rotated, w -> (1-lam) w + sqrt(1-(1-lam)^2) n. ORIGINAL model only.
n: rand = w of another random token of the text (same covariance as w); iso = Gaussian with the energy of w. pure = no noise added, w -> (1-lam) w.
usage: phi.py q|s|b"""
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory")
from common import *
import common, carto_any as cy
w_=sys.argv[1]; T=1024
sid,rev={"q":(ID,REV),"s":("HuggingFaceTB/SmolLM2-360M","f8027fd0eaeea54caa13c31d31b9fdc459c38b49"),"b":("Qwen/Qwen3-1.7B-Base","ea980cb0a6c2ae4b936e82123acc929f1cec04c1")}[w_]
common.ID,common.REV=sid,rev; m=cy.load_model(sid,rev); V=m.embed_tokens.weight.T; P=pe(m,T); X=torch.stack([wins(T,3,3)[i] for i in (0,1,3,4)]); h=m.embed_tokens(X)
for b in m.layers: h=b(h,attention_mask=None,position_embeddings=P)
u=m.norm(h)[:,5:T-1:8].reshape(-1,h.shape[-1]); mu=u.mean(0); w=u-mu; la=(u@V).log_softmax(-1); p=la.exp(); kl=lambda x:float((p*(la-(x@V).log_softmax(-1))).sum(-1).mean())
g=torch.Generator().manual_seed(0); nr=lambda:w[torch.randperm(len(w),generator=g)]
def ni(): z=torch.randn(w.shape,generator=g); return z*(w.square().sum(-1).mean()/w.shape[1]).sqrt()
lam=np.array([.0025,.005,.01,.02,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.]); out=np.zeros((3,len(lam)))
for i,l in enumerate(lam): s=(1-(1-l)**2)**.5; out[:,i]=[np.mean([kl(mu+(1-l)*w+s*nr()) for _ in range(3)]),kl(mu+(1-l)*w+s*ni()),kl(mu+(1-l)*w)]
np.savez(f"phi_{w_}.npz",lam=lam,phi=out); np.set_printoptions(precision=3,suppress=True,linewidth=200)
print(w_,"tokens",len(u),"context share",float(w.square().sum()/u.square().sum()),"\n lam ",lam,"\n rand",out[0],"\n iso ",out[1],"\n pure",out[2],"\n Phi/lam rand",out[0]/lam)
import mapsall
for (k,r),(a,b) in sorted(mapsall.M.items()):
    if {"q":"q","s":"s","b":"17"}[w_]!=k: continue
    K=np.r_[a,b]
    for nm,ph in (("rand",out[0]),("iso",out[1])):
        inv=lambda y:np.interp(y,np.r_[0,ph],np.r_[0,lam]); L=np.array([inv(y) for y in K]); f=lambda x:np.interp(x,np.r_[0,lam],np.r_[0,ph]); J=lambda x:f(1-np.prod(1-x)); n=len(a)
        print(f" rate {r} {nm}: S {K.sum():.3f} -> lam_J {1-np.prod(1-L):.3f} E0 {J(L):.3f} ratio {J(L)/K.sum():.3f} | mlp {J(L[:n])/a.sum():.2f} attn {J(L[n:])/b.sum():.2f}")
