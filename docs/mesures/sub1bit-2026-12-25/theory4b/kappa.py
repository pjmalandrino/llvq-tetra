import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory")
from common import *
import common, carto_any as cy
np.set_printoptions(precision=2,suppress=True,linewidth=200)
for w in sys.argv[1:]:
    sid,rev={"q":(ID,REV),"s":("HuggingFaceTB/SmolLM2-360M","f8027fd0eaeea54caa13c31d31b9fdc459c38b49"),"b":("Qwen/Qwen3-1.7B-Base","ea980cb0a6c2ae4b936e82123acc929f1cec04c1")}[w]
    common.ID,common.REV=sid,rev; m=cy.load_model(sid,rev); T=512; P=pe(m,T); X=torch.stack(wins(T,2,2)); h=m.embed_tokens(X)
    for b in m.layers: h=b(h,attention_mask=None,position_embeddings=P)
    V=m.embed_tokens.weight; u=m.norm(h)[:,1:-1:4].reshape(-1,h.shape[-1]); g=m.norm.weight; p=(u@V.T).softmax(-1); mu=p@V; s2=(p@V.square())-mu.square(); kap=.5*(s2*g.square()).sum(-1); z=u@V.T; vz=(p*z.square()).sum(-1)-(p*z).sum(-1)**2
    q=np.load(f"prof_{w}.npz"); D=float(q["D"]); G=q["R"][0][:,-1]/D; dil=q["nrm"][1:]/q["nrm"][-1]; k=q["K"][0]/D
    print(w,"kappa derived from the readout",float(kap.mean().round(decimals=3)),"measured at the last site",round(k[-1],3),"| half variance of the logits under p",float(vz.mean()/2))
    i=np.arange(1,len(G),6); print("  site",i); print("  transport of an iso error",G[i]); print("  dilution |h_l|^2/|h_L|^2  ",dil[i]); print("  amplification             ",(G/dil)[i]); print("  k_l",k[i],"k/G",(k/G)[i])
    print("  body k_l iso: mean over first 75% sites",k[:int(.75*len(k))].mean(),"sd/mean",k[:int(.75*len(k))].std()/k[:int(.75*len(k))].mean(), "log-range of dilution there",dil[:int(.75*len(k))].min(),dil[:int(.75*len(k))].max())
