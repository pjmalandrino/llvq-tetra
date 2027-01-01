"""Coded untrained splices of Qwen3-1.7B at 1.0 b/w, as theory/build_smol.py, a range of blocks at a time. usage: build17.py lo hi"""
import os,sys
for v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS"): os.environ[v]="4"
os.environ["HF_HUB_OFFLINE"]="1"; sys.dont_write_bytecode=True
sys.path.insert(0,"/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit")
from pathlib import Path
import carto as ca, carto_any as cy, torch
ca.ch.load_model=cy.load_model
from safetensors.torch import save_file
torch.set_num_threads(4); O=Path(__file__).parent/"untrained"
a=ca.parse_args(["--model","Qwen/Qwen3-1.7B-Base","--revision","ea980cb0a6c2ae4b936e82123acc929f1cec04c1","--device","cpu","--threads","4","--calib","8","--no-float",
 "--kl-windows","2","--candidates","product,neurons","--out",str(O),"--tag","b17","--blocks",f"{sys.argv[1]}-{sys.argv[2]}"])
class M(ca.Map):
    def read(s,L,group,V,Yv,final,built):
        for (c,kind),(w,bits,info,sec) in built.items():
            if kind=="coded": save_file({t:torch.as_tensor(x).float().contiguous().clone() for t,x in w.items()},str(s.out/f"{L:02d}.{group}.{kind}.safetensors"))
        s.say(f"saved {L} {group}")
    def mlp(s,L,S,Ys,V,Yv,f,want): super().mlp(L,S,Ys,V,Yv,f,[w for w in want if w[0]=="neurons"])
    def attn(s,L,S,Ys,V,Yv,f,want): super().attn(L,S,Ys,V,Yv,f,[w for w in want if w[0]=="product"])
M(a).run()
