"""Numpy forward of Qwen3-0.6B-Base on a few train windows; memory of each rounded group under displacements of equal norm.
usage: real.py bits nwin T"""
import numpy as np,json,struct,glob,os,sys,time
P=glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/da87*/"))[0]
cfg=json.load(open(P+"config.json")); D=cfg["hidden_size"]; NH=cfg["num_attention_heads"]; NK=cfg["num_key_value_heads"]; HD=cfg["head_dim"]; EPS=cfg["rms_norm_eps"]; TH=cfg.get("rope_theta",1e6); NB=cfg["num_hidden_layers"]
W={}
for f in glob.glob(P+"*.safetensors"):
    raw=np.memmap(f,mode="r",dtype=np.uint8); n=struct.unpack("<Q",raw[:8].tobytes())[0]; hd=json.loads(raw[8:8+n].tobytes())
    for k,v in hd.items():
        if k=="__metadata__": continue
        a,z=v["data_offsets"]; b=raw[8+n+a:8+n+z]
        if v["dtype"]=="BF16": x=np.frombuffer(b.tobytes(),np.uint16).astype(np.uint32)<<16; x=x.view(np.float32)
        elif v["dtype"]=="F16": x=np.frombuffer(b.tobytes(),np.float16).astype(np.float32)
        else: x=np.frombuffer(b.tobytes(),np.float32)
        W[k]=x.reshape(v["shape"])
bits,NW,T=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])
STEP={2:.9957,3:.586,4:.3352,5:.1881,6:.1041}
def rtn(M,b):
    n=2**b; r=np.sqrt((M**2).mean(1,keepdims=True)); be=None
    for g in np.linspace(.4,3,60):
        s=(STEP[b]*g*r).astype(np.float32); Q=(np.clip(np.floor(M/s),-(n//2),n//2-1)+.5)*s; e=((M-Q)**2).sum(1,keepdims=True)
        if be is None: be,B=e,Q
        else: u=e<be; be=np.where(u,e,be); B=np.where(u,Q,B)
    return B.astype(np.float32)
L=lambda i,s:f"model.layers.{i}.{s}.weight"
AT=["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj"]; ML=["mlp.gate_proj","mlp.up_proj","mlp.down_proj"]
def rms(x,g): return x/np.sqrt((x**2).mean(-1,keepdims=True)+EPS)*g
inv=1/(TH**(np.arange(0,HD,2)/HD)); ang=np.arange(T)[:,None]*inv; CO=np.cos(np.concatenate([ang,ang],-1)).astype(np.float32); SI=np.sin(np.concatenate([ang,ang],-1)).astype(np.float32)
rot=lambda x:x*CO+np.concatenate([-x[...,HD//2:],x[...,:HD//2]],-1)*SI
mask=np.triu(np.full((T,T),-1e30,np.float32),1)
def silu(x): return x/(1+np.exp(-np.clip(x,-60,60)))
def attn(i,x,w):
    y=rms(x,W[L(i,"input_layernorm")]); q,k,v=(y@w[j].T for j in range(3)); s=y.shape[:2]
    q=rot(rms(q.reshape(*s,NH,HD),W[L(i,"self_attn.q_norm")]).transpose(0,2,1,3)); k=rot(rms(k.reshape(*s,NK,HD),W[L(i,"self_attn.k_norm")]).transpose(0,2,1,3)); v=v.reshape(*s,NK,HD).transpose(0,2,1,3)
    k=np.repeat(k,NH//NK,1); v=np.repeat(v,NH//NK,1); z=q@k.transpose(0,1,3,2)/np.sqrt(HD)+mask; z-=z.max(-1,keepdims=True); A=np.exp(z); A/=A.sum(-1,keepdims=True)
    return (A@v).transpose(0,2,1,3).reshape(*s,-1)@w[3].T
def mlp(i,x,w):
    y=rms(x,W[L(i,"post_attention_layernorm")]); return (silu(y@w[0].T)*(y@w[1].T))@w[2].T
def F(k,x,w): return (attn if k%2==0 else mlp)(k//2,x,w)
if __name__=="__main__":
    t0=time.time(); ids=np.load(os.path.expanduser("~/llvq-sub1bit-runs/synth2/cache/ids_da87bfb608c1_train.npy")).ravel()
    st=[40000+i*9973 for i in range(NW)]; X=np.stack([ids[s:s+T] for s in st])
    H=W["model.embed_tokens.weight"][X].astype(np.float32); d=np.zeros_like(H); rng=np.random.default_rng(0); rows=[]
    for k in range(2*NB):
        w0=[W[L(k//2,n)] for n in (AT if k%2==0 else ML)]; w1=w0 if k==0 else [rtn(m,bits) for m in w0]
        g=F(k,H,w0)
        if k>1:
            hn=np.linalg.norm(H,axis=-1,keepdims=True); dn=np.linalg.norm(d,axis=-1,keepdims=True)
            e0=(F(k,H,w1)-g)/hn; sl=np.s_[:,1:]; E0=(e0[sl]**2).sum()
            al=(H*d).sum(-1,keepdims=True)/hn**2; perp=d-al*H; perp*=dn/np.maximum(np.linalg.norm(perp,axis=-1,keepdims=True),1e-9)
            pi=rng.permutation(NW*(T-1)); r=(d/np.maximum(hn,1e-9))[sl].reshape(-1,D)[pi].reshape(NW,T-1,D); sh=np.zeros_like(d); sh[sl]=r; sh*=dn/np.maximum(np.linalg.norm(sh,axis=-1,keepdims=True),1e-9)
            iso=rng.standard_normal(d.shape).astype(np.float32); iso*=dn/np.linalg.norm(iso,axis=-1,keepdims=True); iso[:,0]=0
            tt=float(((d**2).sum(-1)/hn[...,0]**2)[sl].mean()); tm=float(np.median(((d**2).sum(-1)/hn[...,0]**2)[sl]))
            def rd(x):
                gx=F(k,H+x,w0); e1=(F(k,H+x,w1)-gx)/hn; c=float((e0*e1)[sl].sum()/E0); r2=float((e1[sl]**2).sum()/E0); gn=g/hn; G=gx/hn; return c,r2,float((gn*G)[sl].sum()/(gn[sl]**2).sum()),float((G[sl]**2).sum()/(gn[sl]**2).sum())
            for nm,x,ss in (("real",d,(.25,.5,1.)),("minus",-d,(.25,.5,1.)),("shuf",sh,(.25,.5,1.)),("mshuf",-sh,(.25,)),("perp",perp,(.5,1.)),("iso",iso,(.25,.5,1.))):
                for s in ss: rows.append((k,"real minus shuf mshuf perp iso".split().index(nm),s,tm*s*s,float(np.mean(al[sl]))*s*(1 if nm!="minus" else -1))+rd(s*x)+(tt*s*s,))
        d=d+F(k,H+d,w1)-g; d[:,0]=0; H=H+g
    lp=H; np.save(os.path.dirname(os.path.abspath(__file__))+f"/real_b{bits}.npy",np.array(rows)); print("done",round(time.time()-t0,1),"s")
    # sanity: next-token loss of the clean model
    f=rms(H,W["model.norm.weight"]); z=f[:, :-1].reshape(-1,D)@W["model.embed_tokens.weight"].T; z-=z.max(-1,keepdims=True); ls=z-np.log(np.exp(z).sum(-1,keepdims=True)); print("ppl clean",round(float(np.exp(-ls[np.arange(len(ls)),X[:,1:].ravel()].mean())),2))
    f=rms(H+d,W["model.norm.weight"]); z2=f[:, :-1].reshape(-1,D)@W["model.embed_tokens.weight"].T; z2-=z2.max(-1,keepdims=True); l2=z2-np.log(np.exp(z2).sum(-1,keepdims=True)); print("joint KL",round(float((np.exp(ls)*(ls-l2)).sum(-1).mean()),4))
