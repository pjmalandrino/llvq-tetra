"""Excess cross-entropy and KL on the runs' own 20 validation windows of 2,048 tokens. No training anywhere.
E0: all of the map's splices at once. SEQ: `down` re-solved on the compressed stream. first=all: position 0 exact after every block;
first=S: exact only from block S-1 on, as in the trained runs (S = 3 on Qwen, 4 on SmolLM2)."""
from common import *
import carto_any as cy
which=sys.argv[1]; T=2048
if which=="q": sid,rev,d,seq,n,S0=ID,REV,"b1.0","seq",28,3
else: sid,rev,d,seq,n,S0="HuggingFaceTB/SmolLM2-360M","f8027fd0eaeea54caa13c31d31b9fdc459c38b49","smol1.0","seq_smol",32,4
m=cy.load_model(sid,rev) if which=="s" else load(); P=pe(m,T); X=[torch.from_numpy(w) for w in sb.grid(sb.split_ids(sid,rev,"validation",R/"cache"),T)[:20]]
def run(x,O=None,lo=0):
    h=m.embed_tokens(x[None]); o=[]
    for l,b in enumerate(m.layers):
        h=b(h,attention_mask=None,position_embeddings=P).clone()
        if O is not None and l>=lo: h[:,0]=O[l]
        o.append(h[:,0].clone())
    return m.norm(h)[0],o
f=[run(x) for x in X]
def put(p):
    for t,w in load_file(str(p)).items(): m.layers[int(p.name[:2])].get_submodule(ch.PATHS[t]).weight.data=w
def sc(name,lo):
    r=np.array([read(m,run(x,o,lo)[0],h,x) for x,(h,o) in zip(X,f)]); print(which,name,f"KL {r[:,0].mean():.4f} CE excess {r[:,1].mean():.4f} se {r[:,1].std(ddof=1)/20**.5:.3f}",flush=True)
for p in sorted((H/"untrained"/d).glob("*.coded.safetensors")): put(p)
sc("E0 first=all",0); sc("E0 first=S",S0-1)
if (H/seq/f"{n-1:02d}.safetensors").exists():
    for p in sorted((H/seq).glob("*.safetensors")): put(p)
    sc("SEQ first=all",0); sc("SEQ first=S",S0-1)
