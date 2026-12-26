"""The trained block-stage models on the same windows as compose.py: KL and cross-entropy excess on the SAME tokens; singles of trained blocks at 1.0."""
from common import *
import sink
T=1024; X=wins(T,3,3); t0=time.perf_counter(); say=lambda *a:print(f"[{time.perf_counter()-t0:6.0f}]",*a,flush=True)
m=load(); P=pe(m,T)
def run(m,x,a=0,h=None):
    h=m.embed_tokens(x[None]) if h is None else h
    for b in m.layers[a:]: h=b(h,attention_mask=None,position_embeddings=P)
    return m.norm(h)[0]
fin=[run(m,x) for x in X]; out={}
def score(mm,name):
    r=np.array([read(mm,run(mm,x),f,x) for x,f in zip(X,fin)]); out[name]=r; say(name,"KL val/train",r[:3,0].mean().round(4),r[3:,0].mean().round(4),"CE excess",r[:3,1].mean().round(4),r[3:,1].mean().round(4)); return r
for b in ("0.5","0.75","1.0","1.5","2.0"):
    for s in ("_s0","_s0_g512"):
        mm=load(); d=R/f"CR_b{b}{s}"; sink.load_sink(mm,d/"sink"); sb.load_recon(mm,str(d/"recon")); score(mm,f"{b}{s}"); del mm
d=R/"CR_b1.0_s0"
for L in range(28):
    mm=load(); w=load_file(str(d/f"recon/block_{L:02d}.safetensors")); ps=dict(mm.named_parameters())
    for k,v in w.items(): ps[k].data.copy_(v)
    import tempfile,shutil
    f=d/f"sink/sink_{L:02d}.npz"
    if f.exists() and L>=3:
        with tempfile.TemporaryDirectory(dir=H) as td: shutil.copy(f,td); sink.load_sink(mm,td)
    score(mm,f"trained block {L} alone"); del mm
np.savez(H/"recon.npz",**out)
