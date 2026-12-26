"""The map's own coded splices (calib 32, seed 0, 1.0 b/w), saved instead of read. build.py Q06|PLE. Subclass of carto.Map loaded through carto_any's family table.
files: w/<model>/<block>.<mlp|attn>.<neurons|product>.safetensors"""
import os,sys
for v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS"): os.environ[v]="4"
os.environ["HF_HUB_OFFLINE"]="1"; sys.dont_write_bytecode=True
W="/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit"; sys.path.insert(0,W)
from pathlib import Path
import carto as ca, carto_any as cy, torch, shutil
from safetensors.torch import save_file
M={"LLA":("unsloth/Llama-3.2-1B","9535bd9b1d1dea6acafbdc4813b728796aeb28da")}
w=sys.argv[1]; O=Path(__file__).parent/"w"; O.mkdir(exist_ok=True)
a=ca.parse_args(["--model",M[w][0],"--revision",M[w][1],"--device","mps","--threads","4","--cache",str(Path(__file__).parent/"cache"),"--calib","32","--kl-windows","2","--no-float","--candidates","product,neurons","--out",str(O),"--tag",w])
ca.ch.load_model=cy.load_model
class B(ca.Map):
    def read(s,L,group,V,Yv,final,built):
        for (c,kind),(x,bits,info,sec) in built.items():
            save_file({t:torch.as_tensor(y).float().cpu().contiguous().clone() for t,y in x.items()},str(s.out/f"{L:02d}.{group}.{c}.safetensors"))
        s.say(f"saved {L} {group} {[(k[0],v[1],v[2],round(v[3],1)) for k,v in built.items()]}")
    def attn(s,L,S,Ys,V,Yv,f,want): super().attn(L,S,Ys,V,Yv,f,[x for x in want if x[0]=="product"])
    def mlp(s,L,S,Ys,V,Yv,f,want): super().mlp(L,S,Ys,V,Yv,f,[x for x in want if x[0]=="neurons"])
if __name__=='__main__':
    m=B(a)
    try: m.run()
    finally: shutil.rmtree(m.tmp,ignore_errors=True)
