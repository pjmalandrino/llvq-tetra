import os, sys, time, numpy as np, torch, torch.nn.functional as F
os.environ["HF_HUB_OFFLINE"]="1"; torch.set_num_threads(2)
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B-Base", torch_dtype=torch.float32).eval()
L = list(m.model.layers)
ids = np.load("/Users/pjmalandrino/llvq-sub1bit-runs/deep/autopsy/tokens.npz")["validation_ids"][:4, :1024]
ids = torch.from_numpy(ids)
@torch.no_grad()
def logp(layers):
    m.model.layers = torch.nn.ModuleList(layers); m.config.num_hidden_layers = len(layers)
    out = []
    for w in ids:
        h = m(input_ids=w[None], use_cache=False).logits[0, 1:].float()   # skip position 0 prediction
        out.append(F.log_softmax(h, -1))
    return out
t0=time.time(); ref = logp(L); print("ref", time.time()-t0, flush=True)
def kl(o): return float(np.mean([ (r.exp()*(r-q)).sum(-1).mean().item() for r,q in zip(ref,o)]))
res = {}
for l in range(len(L)):
    res[l] = kl(logp([x for i,x in enumerate(L) if i != l])); print(l, round(res[l],4), round(time.time()-t0), flush=True)
order = sorted(range(3,27), key=lambda l: res[l])
for k in (2,4,7):
    drop = set(order[:k]); print("drop", sorted(drop), "KL", round(kl(logp([x for i,x in enumerate(L) if i not in drop])),4), flush=True)
