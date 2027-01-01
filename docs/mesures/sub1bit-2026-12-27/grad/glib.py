"""Torch CPU forward of Qwen3-0.6B-Base written out by hand (loading code after unify/TOY/real.py), two 3-bit coders built here."""
import torch,numpy as np,json,struct,glob,os,sys,time
torch.set_num_threads(6)
P=glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/da87*/"))[0]
cfg=json.load(open(P+"config.json")); D=cfg["hidden_size"]; NH=cfg["num_attention_heads"]; NK=cfg["num_key_value_heads"]; HD=cfg["head_dim"]; EPS=cfg["rms_norm_eps"]; TH=cfg.get("rope_theta",1e6); NB=cfg["num_hidden_layers"]
W={}
for f in glob.glob(P+"*.safetensors"):
    raw=np.memmap(f,mode="r",dtype=np.uint8); n=struct.unpack("<Q",raw[:8].tobytes())[0]; hd=json.loads(raw[8:8+n].tobytes())
    for k,v in hd.items():
        if k=="__metadata__": continue
        a,z=v["data_offsets"]; b=raw[8+n+a:8+n+z]
        if v["dtype"]=="BF16": x=(np.frombuffer(b.tobytes(),np.uint16).astype(np.uint32)<<16).view(np.float32)
        elif v["dtype"]=="F16": x=np.frombuffer(b.tobytes(),np.float16).astype(np.float32)
        else: x=np.frombuffer(b.tobytes(),np.float32).copy()
        W[k]=torch.from_numpy(x.reshape(v["shape"]).copy())
L=lambda i,s:f"model.layers.{i}.{s}.weight"
AT=["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj"]; ML=["mlp.gate_proj","mlp.up_proj","mlp.down_proj"]
T=int(os.environ.get("WT",256))
inv=1/(TH**(torch.arange(0,HD,2).double()/HD)); ang=torch.arange(T)[:,None]*inv; CO=torch.cat([ang,ang],-1).cos().float(); SI=torch.cat([ang,ang],-1).sin().float()
def rms(x,g): return x/(x.square().mean(-1,keepdim=True)+EPS).sqrt()*g
def rot(x): return x*CO+torch.cat([-x[...,HD//2:],x[...,:HD//2]],-1)*SI
MASK=torch.full((T,T),float("-inf")).triu(1)
gam=lambda k:W[L(k//2,"input_layernorm" if k%2==0 else "post_attention_layernorm")]
names=lambda k:[L(k//2,n) for n in (AT if k%2==0 else ML)]
def attn(i,x,w,tap=None):
    y=rms(x,W[L(i,"input_layernorm")]); q,k,v=(y@w[j].T for j in range(3)); s=y.shape[:2]
    q=rot(rms(q.reshape(*s,NH,HD),W[L(i,"self_attn.q_norm")]).transpose(1,2)); k=rot(rms(k.reshape(*s,NK,HD),W[L(i,"self_attn.k_norm")]).transpose(1,2)); v=v.reshape(*s,NK,HD).transpose(1,2)
    k=k.repeat_interleave(NH//NK,1); v=v.repeat_interleave(NH//NK,1); A=(q@k.transpose(2,3)/HD**.5+MASK).softmax(-1); u=(A@v).transpose(1,2).reshape(*s,-1)
    if tap is not None: tap+= [y,u]
    return u@w[3].T
def mlp(i,x,w,tap=None):
    y=rms(x,W[L(i,"post_attention_layernorm")]); u=torch.nn.functional.silu(y@w[0].T)*(y@w[1].T)
    if tap is not None: tap+= [y,u]
    return u@w[2].T
def F(k,x,w,tap=None): return (attn if k%2==0 else mlp)(k//2,x,w,tap)
def FB(k,x,w,bs=20): return torch.cat([F(k,x[i:i+bs],w) for i in range(0,len(x),bs)])
def grid_(G):  # G rows x 128 : min-max 3-bit grid with zero point
    lo=G.min(1,keepdim=True)[0].clamp_max(0); hi=G.max(1,keepdim=True)[0].clamp_min(0); s=((hi-lo)/7).clamp_min(1e-9); z=(-lo/s).round(); return s,z
qz=lambda x,s,z:((x/s+z).round().clamp(0,7)-z)*s
def r3(M):
    return torch.cat([qz(g,*grid_(g)) for g in M.split(128,1)],1)
def gptq3(M,H,damp=.01):
    M=M.clone().double(); H=H.double().clone(); n=len(H); H+=torch.eye(n).double()*damp*H.diagonal().mean(); Hi=torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)),upper=True).float(); M=M.float(); Q=torch.zeros_like(M)
    for a in range(0,n,128):
        b=min(a+128,n); s,z=grid_(M[:,a:b]); E=torch.zeros(len(M),b-a); B=M[:,a:b].clone()
        for j in range(b-a):
            q=qz(B[:,j:j+1],s,z); Q[:,a+j:a+j+1]=q; e=(B[:,j:j+1]-q)/Hi[a+j,a+j]; B[:,j:]-=e@Hi[a+j:a+j+1,a+j:b]; E[:,j:j+1]=e
        M[:,b:]-=E@Hi[a:b,b:]
    return Q
ids=np.load(os.path.expanduser("~/llvq-sub1bit-runs/synth2/cache/ids_da87bfb608c1_train.npy")).ravel()
NMS,NFT,NHO,NC=(4,80,16,128) if T==256 else (4,12,4,64)
_r=np.random.default_rng(5); _st=_r.permutation(len(ids)//T-1)[:NMS+NFT+NHO+NC]*T
XX=torch.from_numpy(np.stack([ids[s:s+T] for s in _st]).astype(np.int64)); XM=XX[:NMS+NFT+NHO]; XC=XX[NMS+NFT+NHO:]
