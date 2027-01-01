"""Amplitude: the output error of a group multiplied by t (y0 + t (y - y0) at the current input). Singles and the joint model."""
from common import *
T=1024; m=load(); X=wins(T,1,2); P=pe(m,T); n=28; t0=time.perf_counter(); say=lambda *a:print(f"[{time.perf_counter()-t0:6.0f}]",*a,flush=True)
TT={"t":1.}; ON=set()
import copy
for L,b in enumerate(m.layers):
    for g,s in (("mlp",b.mlp),("attn",b.self_attn)):
        alt=copy.deepcopy(s); w=load_file(str(H/f"untrained/b1.0/{L:02d}.{g}.coded.safetensors"))
        for k,v in w.items(): getattr(alt,k+"_proj").weight.data=v
        def hook(mod,a,kw,o,alt=alt,key=(L,g)):
            if key not in ON: return None
            q=alt(*a,**kw); return o+TT["t"]*(q-o) if torch.is_tensor(o) else (o[0]+TT["t"]*(q[0]-o[0]),*o[1:])
        s.register_forward_hook(hook,with_kwargs=True)
def run(x,O=None):
    h=m.embed_tokens(x[None]); o=[]
    for L,b in enumerate(m.layers):
        h=b(h,attention_mask=None,position_embeddings=P).clone()
        if O is not None: h[:,0]=O[L]
        o.append(h[:,0].clone())
    return m.norm(h)[0],o
fin=[run(x) for x in X]; res={}
def sc(name):
    r=np.array([read(m,run(x,f[1])[0],f[0],x) for x,f in zip(X,fin)]); res[name+f" t{TT['t']}"]=r; return r[:,0].mean(),r[:,1].mean()
ALL=[(L,g) for L in range(n) for g in ("mlp","attn")]
ON.update(ALL); v=[]
for t in (.125,.25,.5,.75,1.): TT["t"]=t; r=sc("joint"); v.append(r[0]); say("joint t",t,"KL %.5f CE excess %.5f"%r)
say("joint local exponents in amplitude",np.round(np.diff(np.log(v))/np.diff(np.log([.125,.25,.5,.75,1.])),2))
tot={.25:0.,1.:0.}
for k in ALL:
    ON.clear(); ON.add(k); v=[]
    for t in ((.25,.5,1.) if k[0] in (0,2,9,15,20,26,27) else (.25,1.)): TT["t"]=t; v.append(sc(str(k))[0]); tot[t]=tot.get(t,0)+v[-1] if t!=.5 else 0
    if len(v)==3: say(k,np.round(v,5),"exponents",np.round(np.log2(np.array(v[1:])/v[:-1]),2))
J=lambda t:res[f"joint t{t}"][:,0].mean()
say("S(.25) %.4f J(.25) %.4f ratio %.3f | S(1) %.4f J(1) %.4f ratio %.3f"%(tot[.25],J(.25),J(.25)/tot[.25],tot[1.],J(1.0),J(1.0)/tot[1.]))
np.savez(H/"tscan.npz",**res)
