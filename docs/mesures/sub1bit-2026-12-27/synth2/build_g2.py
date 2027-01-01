"""The 1-bit container of theory7a (carto.py's builder: calib 32, seed 0, 1.0 b/w; mlp neurons, attention product) on the random twin G. No splice is run in the model."""
import os,sys
for v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS"): os.environ[v]="4"
os.environ["HF_HUB_OFFLINE"]="1"; sys.dont_write_bytecode=True
W="/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit"; sys.path.insert(0,W)
from pathlib import Path
import carto as ca, carto_any as cy, torch, shutil, re
from safetensors.torch import save_file
S=Path(__file__).parent; ID,REV="Qwen/Qwen3-0.6B-Base","da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
src=(S/"bench3.py").read_text(); exec(src[src.index("def _init"):src.index("_setnet=")])
_lm=cy.load_model; ca.ch.load_model=lambda i,r:_init(_lm(i,r))
class B(ca.Map):
    def read(s,L,group,V,Yv,final,built):
        for (c,kind),(x,bits,info,sec) in built.items(): save_file({t:torch.as_tensor(y).float().cpu().contiguous().clone() for t,y in x.items()},str(s.out/f"{L:02d}.{group}.{c}.safetensors"))
        s.say(f"saved {L} {group} {[(k[0],v[1],v[2],round(v[3],1)) for k,v in built.items()]}")
    def attn(s,L,S_,Ys,V,Yv,f,want): super().attn(L,S_,Ys,V,Yv,f,[x for x in want if x[0]=="product"])
    def mlp(s,L,S_,Y,V,Yv,f,want): super().mlp(L,S_,Y,V,Yv,f,[x for x in want if x[0]=="neurons"])
if __name__=="__main__":
    a=ca.parse_args(["--model",ID,"--revision",REV,"--device","mps","--threads","4","--cache",str(S/"cache"),"--calib","32","--kl-windows","2","--no-float","--candidates","product,neurons","--out",str(S/"w"),"--tag","G_neurons"])
    m=B(a)
    try: m.run()
    finally: shutil.rmtree(m.tmp,ignore_errors=True)
