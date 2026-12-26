import os,sys
for v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS"): os.environ[v]="4"
os.environ["HF_HUB_OFFLINE"]="1"; sys.dont_write_bytecode=True
W="/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit"; sys.path.insert(0,W); sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/ideas/sink")
from pathlib import Path
import sandbox as sb, numpy as np, torch, torch.nn.functional as F, time
from safetensors.torch import load_file
torch.set_num_threads(4); torch.set_grad_enabled(False)
R=Path.home()/"llvq-sub1bit-runs"; H=R/"theory"
ID,REV="Qwen/Qwen3-0.6B-Base","da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
ch=sb.ch
def load(): 
    m=ch.load_model(ID,REV)
    for p in m.parameters(): p.requires_grad_(False)
    return m
def wins(T,nv,nt):
    val=sb.grid(sb.split_ids(ID,REV,"validation",R/"cache"),2048)[:nv]
    cal=sb.grid(sb.split_ids(ID,REV,"train",R/"cache"),2048); tr=cal[np.random.default_rng(0).permutation(len(cal))[-nt:]]   # the map's own KL windows
    return [torch.from_numpy(w[:T]) for w in val]+[torch.from_numpy(w[:T]) for w in tr]
def pe(m,T): return m.rotary_emb(torch.zeros(1,1,m.config.hidden_size),torch.arange(T)[None])
def read(m,h,lt,ids):
    """(KL to the original, cross-entropy excess), positions 1..T-2 predicting the next token"""
    k=c=0.; n=len(ids)-1
    for p in range(1,n,256):
        q=slice(p,min(p+256,n)); a=F.log_softmax(lt[q]@m.embed_tokens.weight.T,-1); b=F.log_softmax(h[q]@m.embed_tokens.weight.T,-1)
        d=a-b; k+=float((a.exp()*d).sum()); c+=float(d.gather(1,ids[q.start+1:q.stop+1,None]).sum())
    return k/(n-1),c/(n-1)
