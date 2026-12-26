"""The map's own untrained splices of the 0.6B at 1.0 b/w (neurons in the MLP, products in the attention), saved instead of read:
carto.py's code path, imported, with `read` replaced by a save. CPU. calib 12 windows instead of 32 (time)."""
import os,sys
for v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS"): os.environ[v]="4"
os.environ["HF_HUB_OFFLINE"]="1"; sys.dont_write_bytecode=True
sys.path.insert(0,"/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit")
from pathlib import Path
import carto as ca, carto_any as cy, torch, time
ca.ch.load_model=cy.load_model
from safetensors.torch import save_file
torch.set_num_threads(4)
O=Path(__file__).parent/"untrained"
a=ca.parse_args(["--model","HuggingFaceTB/SmolLM2-360M","--revision","f8027fd0eaeea54caa13c31d31b9fdc459c38b49","--device","cpu","--threads","4","--calib","12",
 "--kl-windows","2","--candidates","product,neurons","--out",str(O),"--tag","smol1.0"])
class M(ca.Map):
    def read(s,L,group,V,Yv,final,built):
        for (c,kind),(w,bits,info,sec) in built.items():
            save_file({t:torch.as_tensor(x).float().contiguous().clone() for t,x in w.items()},str(s.out/f"{L:02d}.{group}.{kind}.safetensors"))
        s.say(f"saved {L} {group} {[ (k,round(v[3],1)) for k,v in built.items()]}")
    def mlp(s,L,S,Ys,V,Yv,f,want): super().mlp(L,S,Ys,V,Yv,f,[w for w in want if w[0]=="neurons"])
    def attn(s,L,S,Ys,V,Yv,f,want): super().attn(L,S,Ys,V,Yv,f,[w for w in want if w[0]=="product"])
M(a).run()
