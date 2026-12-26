"""E0 at another rate, 0.6B: all groups together, same 6 windows as compose.py. usage: joint_only.py <dir>"""
from common import *
T=1024; m=load(); X=wins(T,3,3); P=pe(m,T)
def run(x,O=None):
    h=m.embed_tokens(x[None]); o=[]
    for l,b in enumerate(m.layers):
        h=b(h,attention_mask=None,position_embeddings=P).clone()
        if O is not None: h[:,0]=O[l]
        o.append(h[:,0].clone())
    return m.norm(h)[0],o
f=[run(x) for x in X]
for L in range(28):
    for g in ("mlp","attn"):
        for t,w in load_file(str(H/f"untrained/{sys.argv[1]}/{L:02d}.{g}.coded.safetensors")).items(): m.layers[L].get_submodule(ch.PATHS[t]).weight.data=w
r=np.array([read(m,run(x,o)[0],h,x) for x,(h,o) in zip(X,f)]); print(sys.argv[1],"E0 KL",r[:,0].mean().round(4),"CE",r[:,1].mean().round(4),r.round(3).tolist())
