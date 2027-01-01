"""CPU check of recipe_geom.py on real matrices, the real coder and real second moments (original model, 4 train windows)."""
import os, sys, time, tempfile
from pathlib import Path
os.environ["HF_HUB_OFFLINE"]="1"
for v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"): os.environ[v]="4"
sys.path.insert(0,str(Path(__file__).parent))
import recipe_geom as g
import numpy as np, torch
from transformers import AutoModel
sb=g.sb; torch.set_num_threads(4)
M="Qwen/Qwen3-0.6B-Base"; REV="da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
cache=Path.home()/"llvq-sub1bit-runs/cache"
ids=sb.grid(sb.split_ids(M,REV,"train",cache),2048)[:4]
model=AutoModel.from_pretrained(M,revision=REV,dtype=torch.float32).eval()
want=[(3,"q"),(3,"gate"),(20,"q"),(20,"gate"),(20,"down"),(0,"k")]; H={}
def hook(key):
    def f(_m,a):
        x=a[0].reshape(-1,a[0].shape[-1]).double(); H[key]=H.get(key,0)+(x.T@x).numpy()/(4*2048)
    return f
hs=[model.layers[L].get_submodule(sb.ch.PATHS[t]).register_forward_pre_hook(hook((L,t))) for L,t in want]
with torch.no_grad():
    for w in ids: model(input_ids=torch.from_numpy(np.asarray(w)).long()[None],use_cache=False)
for h in hs: h.remove()
tmp=Path(tempfile.mkdtemp()); sb.pin_matquant(tmp)
plain=sb.Stage.matquant; calls=[]
def record(stage,code,pairs):
    got=plain(stage,code,pairs)
    for n in pairs: calls.append((n,np.asarray(pairs[n][0],np.float64),np.asarray(pairs[n][1],np.float64),got[n][0].copy(),got[n][1]["proxy_rel"]))
    return got
sb.Stage.matquant=record
rng=np.random.default_rng(0)
for L,t in want:
    W=model.layers[L].get_submodule(sb.ch.PATHS[t]).weight.detach().numpy().copy(); h=(H[L,t]+H[L,t].T)/2
    if t in "qk":
        st=sb.Stage({f"L{L}.{t}":W},h,(0,f"L{L}","q"),tmp,4,0)
        sb.c_lr_mq({"q":336,"k":264}[t]*2*sum(W.shape)/W.size,"tetra",48)(st,[f"L{L}.{t}"])
    else:
        I=np.sort(rng.permutation(3072)[:1482]); st=sb.Stage({},h,(0,f"L{L}",t),tmp,4,0)
        X,G=(W[I],h) if t=="gate" else (W[:,I],h[np.ix_(I,I)])
        record(st,"tetra",{f"L{L}.{t}.K":sb.pad_input(X,G)})
sb.Stage.matquant=plain
print("call            m(padded)  arm  k  share    s      dist ratio-1   Fro2 new/old  damped-metric new/old")
for n,W,Hm,Wh,pr in calls:
    m=g.real_inputs(W,Hm); e=Wh[:,:m].astype(np.float64)-W[:,:m]; h=Hm[:m,:m]
    mine=g.energy(Wh.astype(np.float64)-W,Hm)/g.energy(W,Hm)
    assert abs(mine/pr-1)<1e-4,(n,mine,pr)
    for arm in g.ARMS:
        t0=time.time(); e2,i=g.transform(arm,e,h); dt=time.time()-t0
        cast=(W[:,:m]+e2).astype(np.float32)
        if arm=="ID": assert np.array_equal(e2,e) and np.array_equal(cast,Wh[:,:m]),n
        r=g.energy(cast.astype(np.float64)-W[:,:m],h)/i["dist"]-1; assert abs(r)<1e-4,(n,arm,r)
        print(f"{n:12s} {m:5d}({W.shape[1]}) {arm:4s} {i.get('k','-')!s:>4s} {i.get('share',0):.3f} {i['s']:8.4f} {r:+.1e} {i['fro2_ratio']:10.4f} {i['damped_ratio']:9.4f}  {dt:.2f} s",flush=True)
for m in (264,336,1024,1482):
    Q=g.rotation(m); print("ROT",m,"orthogonality",f"{abs(Q.T@Q-np.eye(m)).max():.1e}")
print("all assertions passed: identity returns e and the coder's float32 output exactly; distortion equal to 1e-4; coder's proxy_rel = undamped ratio")
