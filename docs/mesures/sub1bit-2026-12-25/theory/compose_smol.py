"""Composition of the map's untrained splices: S (one group at a time) against all at once, on the same windows, first position
restored after every block. Fisher Gram of the single perturbations at the final state."""
from common import *
import carto_any as cy
ID,REV='HuggingFaceTB/SmolLM2-360M','f8027fd0eaeea54caa13c31d31b9fdc459c38b49'
import common
common.ID,common.REV=ID,REV
T=1024; m=cy.load_model(ID,REV); X=wins(T,3,3); P=pe(m,T); n=32
U={}
for L in range(n):
    for g in ("mlp","attn"):
        for kind in ("coded","float"): U[L,g,kind]=load_file(str(H/f"untrained/smol1.0/{L:02d}.{g}.{kind}.safetensors"))
W0={(L,t):m.layers[L].get_submodule(ch.PATHS[t]).weight.data for L in range(n) for t in ch.PATHS}
def put(L,g,kind,t=1.):
    for k,w in U[L,g,kind].items():
        o=W0[L,k]; m.layers[L].get_submodule(ch.PATHS[k]).weight.data = w if t==1 else o+t*(w-o)   # t<1: only for groups whose gauge is trivial (mlp)
def back(L,g):
    for k in U[L,g,"coded"]: m.layers[L].get_submodule(ch.PATHS[k]).weight.data=W0[L,k]
def blk(L,h,O): 
    h=m.layers[L](h,attention_mask=None,position_embeddings=P).clone(); h[:,0]=O[L+1][:,0]; return h
say=lambda *a:print(f"[{time.perf_counter()-t0:6.0f}]",*a,flush=True); t0=time.perf_counter()
O=[]
for x in X:
    h=m.embed_tokens(x[None]); o=[h]
    for L in range(n): h=m.layers[L](h,attention_mask=None,position_embeddings=P); o.append(h)
    O.append(o)
fin=[m.norm(o[-1])[0] for o in O]; say("original done")
POS=np.arange(5,T-1,16)
def tail(L,h,o):
    for l in range(L,n): h=blk(l,h,o)
    return m.norm(h)[0]
def score(hs): return np.array([read(m,h,f,x) for h,f,x in zip(hs,fin,X)])   # windows x (KL, CE)
save={}
def joint(name,sel,kind,t=1.):
    for L,g in sel: put(L,g,kind,t)
    s0=min(L for L,_ in sel); hs=[tail(s0,o[s0],o) for o in O]; r=score(hs); save[name]=r
    for L,g in sel: back(L,g)
    say(name,"KL val/train",r[:3,0].mean().round(4),r[3:,0].mean().round(4),"CE excess",r[:3,1].mean().round(4),r[3:,1].mean().round(4)); return hs
ALL=[(L,g) for L in range(n) for g in ("mlp","attn")]
hj=joint("J coded all",ALL,"coded"); joint("J float all",ALL,"float")
for lo,hi in ((0,1),(0,4),(1,32),(4,14),(14,23),(23,32)): joint(f"J coded blocks {lo}-{hi-1}",[(L,g) for L in range(lo,hi) for g in ("mlp","attn")],"coded")
joint("J coded mlp only",[(L,"mlp") for L in range(n)],"coded"); joint("J coded attn only",[(L,"attn") for L in range(n)],"coded")
DH={}
for L,g in ALL:
    hs=joint(f"1 {L} {g} coded",[(L,g)],"coded"); DH[L,g]=torch.cat([(h-f)[POS] for h,f in zip(hs,fin)])
    joint(f"1 {L} {g} float",[(L,g)],"float") if False else None
np.savez(H/"compose_smol.npz",**save)
f=torch.cat([f[POS] for f in fin]); D=torch.stack([DH[k] for k in ALL]); Dj=torch.cat([(h-g)[POS] for h,g in zip(hj,fin)])
torch.save({"D":D.half(),"f":f,"Dj":Dj,"keys":ALL},H/"dh_smol.pt"); say("done")
