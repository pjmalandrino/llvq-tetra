"""wiring: my forward against transformers on 2 windows"""
from dglib import *
from transformers import AutoModelForCausalLM
m=AutoModelForCausalLM.from_pretrained(P,dtype=torch.float32,local_files_only=True,attn_implementation="eager").eval(); X=XX[:2]
with torch.no_grad():
    h=W["model.embed_tokens.weight"][X]
    for k in range(2*NB): h=h+F(k,h,[W[n] for n in names(k)])
    z=rms(h,W["model.norm.weight"])@W["lm_head.weight"].T; y=m(X).logits; ce=lambda z:float(torch.nn.functional.cross_entropy(z[:,:-1].reshape(-1,z.shape[-1]),X[:,1:].reshape(-1)))
    print("relative logit gap",float((z-y).norm()/y.norm()),"loss mine",ce(z),"transformers",ce(y))
