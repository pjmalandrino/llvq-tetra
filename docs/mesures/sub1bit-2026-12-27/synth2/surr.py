"""LAW K (kernel memory). The coder enters only through S, the covariance of its weight error over INPUT directions, taken from the coder's RECIPE and not from its realised error (with S = dW'dW read on the realised dW, x'S x' = <e,e'> is an identity for a linear map, not a prediction).
 rounding: S isotropic. GPTQ: the feedback leaves (W-Q)L white, so S = (damped H)^-1.
Surrogate coder: W + z L^-1 (GPTQ) or W + z (rounding), z Gaussian, every row brought to the row error of the real coder (Hessian metric for GPTQ, plain norm for rounding: the scale only). Written as a kind '<kind>K'. All non-linearities, Q and Q' are then handled by the same read-out as the real coder: no aggregation formula.
usage: surr.py q net kind"""
import sys; net,kind=sys.argv[2:4]; from bench2 import *
from safetensors.torch import save_file
from scipy.linalg import solve_triangular
setnet(net); setkind(kind); out=SY/f"w/{net}_{kind}K"; out.mkdir(exist_ok=True); h=b.org.embed_tokens(X); rg=np.random.default_rng(41); GQ=kind[:4]=="gptq"
for k in range(N):
    B=b.org.layers[k//2]; C={}; hk=[B.get_submodule(ch.PATHS[t]).register_forward_pre_hook(lambda m,z,t=t:C.__setitem__(t,C.get(t,0)+dbl((lambda y:y.T@y)(z[0][:,1:].reshape(-1,z[0].shape[-1]))))) for t in NAMES(k)] if GQ else []
    g=bat(lambda x:b.raw(b.org,k,x),h); [x.remove() for x in hk]; h=h+g
    if k==0: continue
    o={}
    for t in NAMES(k):
        W0=dbl(B.get_submodule(ch.PATHS[t]).weight.data).numpy(); D=dbl(b.m.layers[k//2].get_submodule(ch.PATHS[t]).weight.data).numpy()-W0; z=rg.standard_normal(D.shape); Hd=None
        if GQ: Hd=(C[t]/(len(X)*(T-1))).numpy(); Hd=Hd+np.eye(len(Hd))*.01*np.trace(Hd)/len(Hd); L=np.linalg.cholesky(Hd); z=solve_triangular(L,z.T,lower=True,trans="T").T     # z L^-1 : (z L^-1) L white
        n_=(lambda Y:((Y@Hd)*Y).sum(1,keepdims=True)) if GQ else (lambda Y:(Y*Y).sum(1,keepdims=True)); D2=z*np.sqrt(n_(D)/n_(z)); o[t]=torch.from_numpy(np.ascontiguousarray(W0+D2)).float().contiguous()
    save_file(o,str(out/f"{k:02d}.safetensors"))
say("surrogate written",net,kind)
