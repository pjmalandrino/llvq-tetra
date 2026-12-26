"""Is the loss of the REPAIRED model the same function of the context lost? State of seqd model at final.py's positions."""
import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory")
from common import *
import common, carto_any as cy
w=sys.argv[1]; T=1024
sid,rev,d,seq={"q":(ID,REV,H/"untrained/b1.0",H/"seqd_q"),"s":("HuggingFaceTB/SmolLM2-360M","f8027fd0eaeea54caa13c31d31b9fdc459c38b49",H/"untrained/smol1.0",H/"seqd_s")}[w]
common.ID,common.REV=sid,rev; S=torch.load(f"final_{w}.pt"); org=cy.load_model(sid,rev); V=org.embed_tokens.weight.data.T; P=pe(org,T); X=torch.stack([wins(T,3,3)[i] for i in (0,1,3,4)]); O=[]; h=org.embed_tokens(X)
for b in org.layers: h=b(h,attention_mask=None,position_embeddings=P); O.append(h[:,0].clone())
u=S["f0"]; la=(u@V).log_softmax(-1); p=la.exp(); kl=lambda D:float((p*(la-((u+D)@V).log_softmax(-1))).sum(-1).mean()); c=u-u.mean(0); W=c.square().sum(); z=np.load(f"phi_{w}.npz"); f=lambda x:np.interp(x,np.r_[0,z["lam"]],np.r_[0,z["phi"][1]])
def show(n,D): D=D.float(); E=D-D.mean(0); l=float(-(E*c).sum()/W); k=kl(D); print(w,n,f"KL {k:.3f} lambda {l:.3f} Phi {f(l):.3f} KL/Phi {k/f(l):.3f} mean shift energy {float(D.mean(0).square().sum()*len(D)/W):.3f}",flush=True)
for n in ("all","mlp","attn"):
    for t in ("0.25","1.0"): show(f"joint {n} t {t}",S[f"J{t}{n}true"])
for r in (0,1):
    for L,b in enumerate(org.layers):
        for q in ((d/f"{L:02d}.mlp.coded.safetensors",d/f"{L:02d}.attn.coded.safetensors") if not r else (seq/f"{L:02d}.safetensors",)):
            for t,x in load_file(str(q)).items(): b.get_submodule(ch.PATHS[t]).weight.data=x
        h=org.embed_tokens(X)
    for L,b in enumerate(org.layers): h=b(h,attention_mask=None,position_embeddings=P).clone(); h[:,0]=O[L]
    show(("before","AFTER")[r]+" repair",org.norm(h)[:,5:T-1:8].reshape(-1,h.shape[-1])-u)
