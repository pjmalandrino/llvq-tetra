import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory")
from common import *
torch.set_num_threads(2)
sys.path.insert(0, W); import sink
X=[torch.from_numpy(w[:1024]) for w in sb.grid(sb.split_ids(ID,REV,"validation",R/"cache"),2048)[:4]]
def fwd(m, skip=()):
    out=[]
    for x in X:
        P=pe(m,len(x)); h=m.embed_tokens(x[None])
        for l,b in enumerate(m.layers):
            if l in skip: continue
            h=b(h,attention_mask=None,position_embeddings=P)
        out.append(m.norm(h)[0])
    return out
T=load(); t0=time.time(); ref=fwd(T)
def kl(G): return float(np.mean([read(T,g,r,x)[0] for g,r,x in zip(G,ref,X)]))
print("orig skip 13 check", round(kl(fwd(T,(13,))),4), round(time.time()-t0), flush=True)
p=Path("/Users/pjmalandrino/llvq-sub1bit-runs/CR_b1.0_s0_g512/recon")
C=load(); sink.load_sink(C,p.parent/"sink"); sb.load_recon(C,p); C.eval()
base=kl(fwd(C)); print("compressed KL", round(base,4), flush=True)
for l in [3,5,7,9,10,11,12,13,14,15,16,18,23,26]:
    print(l, "D", round(kl(fwd(C,(l,)))-base,4), round(time.time()-t0), flush=True)
for s in [(13,14),(12,13,14),(7,12,13,14)]:
    print(s, "D", round(kl(fwd(C,s))-base,4), flush=True)
