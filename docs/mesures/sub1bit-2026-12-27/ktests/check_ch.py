"""Independent read of the saved CH and U files (CPU): kept units, ranks, coding error of v, and what the global stage changed."""
import glob, os, torch
from safetensors.torch import load_file
torch.set_num_threads(2)
R=os.path.expanduser("~/llvq-sub1bit-runs/")
hub=glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots/da87*/model*.safetensors"))
P={}
for f in hub: P|=load_file(f)
P={k.removeprefix("model."):v.float() for k,v in P.items()}
rank=lambda M:int((torch.linalg.svdvals(M.double())>1e-5*torch.linalg.matrix_norm(M.double(),2)).sum())
for L in (0,3,20,27):
    a,b=(load_file(f"{R}{n}/recon/block_{L:02d}.safetensors") for n in("CH_b1.0_s0","CH_b1.0_s0_g512"))
    if L==0: print({k:(tuple(v.shape),v.dtype) for k,v in a.items()}, len(b))
    for k,x in b.items():
        if x.ndim<2: continue
        t=k.split(".")[-2]; x=x.float()
        rows=int((x.abs().sum(1)>0).sum()); cols=int((x.abs().sum(0)>0).sum())
        line=f"block {L} {t}: nonzero rows {rows} cols {cols} rank {rank(x)}"
        y=a[k].float() if k in a else None
        if y is not None:
            m=y.abs()>1e-3*y.abs().max(); q=torch.where(m,x/torch.where(m,y,torch.ones(())),torch.nan)
            r=q.nanmedian(1,keepdim=True).values; c=(q/r).nanmedian(0,keepdim=True).values
            fit=r.nan_to_num()*c.nan_to_num()*y
            line+=f" | after = row x col scales x before, residual {float((x-fit).norm()/x.norm()):.1e}, moved {float((x-y).norm()/y.norm()):.3f}"
        if t=="v_proj" and y is not None:
            keep=y.abs().sum(1)>0
            s=torch.linalg.svdvals((y[keep]).double()); 
            W=P[k if k in P else k]; W_span=W.double(); Y=y[keep].double()
            z=torch.linalg.lstsq(W_span.T,Y.T).solution  # W square: trivial span
            line+=f" | |v kept| {float(Y.norm()):.3f} of original {float(W.norm()):.3f}"
        print(line,flush=True)
