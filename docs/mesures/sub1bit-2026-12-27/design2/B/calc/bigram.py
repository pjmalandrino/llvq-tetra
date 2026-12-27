import os, numpy as np, collections
os.environ["HF_HUB_OFFLINE"]="1"; os.environ["HF_DATASETS_OFFLINE"]="1"
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base")
cache = "/Users/pjmalandrino/llvq-sub1bit-runs/cache/ids_da87bfb608c1_train.npy"
ids = np.load(cache); print("train tokens", len(ids))
V = 151936
uni = np.bincount(ids, minlength=V)
key = ids[:-1]*V + ids[1:]
bk, bc = np.unique(key, return_counts=True)
bd = dict(zip(bk.tolist(), bc.tolist()))
d = np.load("/Users/pjmalandrino/llvq-sub1bit-runs/deep/autopsy/tokens.npz")
vid = d["validation_ids"]; nt = d["validation_nt"]; ns = d["validation_ns"]; kl = d["validation_kl"]
inp = vid[:, :-1].ravel(); tgt = vid[:, 1:].ravel(); ex = (ns - nt).ravel(); nt = nt.ravel(); kl = kl.ravel()
cin = uni[inp]
pb = np.array([bd.get(int(a)*V+int(b), 0) for a, b in zip(inp, tgt)]) / np.maximum(cin, 1)
tot = ex.sum(); print("excess mean", ex.mean(), "KL mean", kl.mean())
m = (pb >= 0.5) & (cin >= 5)
print("E1 share tokens", m.mean(), "share excess", ex[m].sum()/tot, "mean excess there", ex[m].mean(), "teacher NLL there", nt[m].mean())
for thr in (0.1, 0.3, 0.5, 0.8):
    mm = (pb >= thr) & (cin >= 5)
    print(f"  pb>={thr}: tok {mm.mean():.3f} excess share {ex[mm].sum()/tot:.3f} mean ex {ex[mm].mean():.3f}")
m2 = nt < 0.1
print("E2 teacher NLL<0.1: tok", m2.mean(), "excess share", ex[m2].sum()/tot, "mean ex", ex[m2].mean())
m3 = m2 & ~m
print("   of which NOT bigram-determined:", m3.mean(), ex[m3].sum()/tot)
# copy: target present earlier in the window
seen = np.zeros_like(m)
k=0
for w in vid:
    s=set([int(w[0])])
    for j in range(1,len(w)):
        seen[k] = int(w[j]) in s; s.add(int(w[j])); k+=1
print("target seen earlier in window: tok", seen.mean(), "excess share", ex[seen].sum()/tot, "mean ex", ex[seen].mean())
print("near-certain AND seen-before:", (m2&seen).mean(), ex[m2&seen].sum()/tot)
print("near-certain AND new to context:", (m2&~seen).mean(), ex[m2&~seen].sum()/tot)
# word-continuation: target token does not start with a space / is a subword piece
pieces = np.array([not tok.convert_ids_to_tokens(int(t)).startswith(("Ġ","Ċ")) for t in tgt])
print("target is a word-internal piece: tok", pieces.mean(), "excess share", ex[pieces].sum()/tot, "mean ex", ex[pieces].mean(), "teacher nll", nt[pieces].mean())
