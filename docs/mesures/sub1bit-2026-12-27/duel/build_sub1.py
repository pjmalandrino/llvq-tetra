"""The 1-bit-and-under containers of theory7a (carto.py's builder, unchanged: attention product, MLP neurons or product, calib 32, seed 0) at a chosen rate. Single groups on the original stream; no assembled pass.
usage: build_sub1.py model rate neurons|product"""
import os,sys
for v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS"): os.environ[v]="4"
os.environ["HF_HUB_OFFLINE"]="1"; sys.dont_write_bytecode=True
W="/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit"; sys.path.insert(0,W)
from pathlib import Path
import carto as ca, carto_any as cy, torch, shutil
from safetensors.torch import save_file
S=Path(__file__).parent; from gq import MOD
w,rate,cont=sys.argv[1:4]; ID,REV=MOD[w]; ca.ch.load_model=cy.load_model
C=S/"cache_c"; C.mkdir(exist_ok=True); ca.sb  # token ids: links to the shared cache, nothing written there
for f in list((S.parent/"cache").glob(f"ids_{REV[:12]}_*.npy"))+list((S/"cache").glob(f"ids_{REV[:12]}_*.npy")):
    if "test" not in f.name and not (C/f.name).exists(): (C/f.name).symlink_to(f)
class B(ca.Map):
    def read(s,L,group,V,Yv,final,built):
        for (c,kind),(x,bits,info,sec) in built.items(): save_file({t:torch.as_tensor(y).float().cpu().contiguous().clone() for t,y in x.items()},str(s.out/f"{L:02d}.{group}.{c}.safetensors"))
        s.say(f"saved {L} {group} {[(k[0],v[1],v[2],round(v[3],1)) for k,v in built.items()]}")
    def attn(s,L,S_,Ys,V,Yv,f,want): super().attn(L,S_,Ys,V,Yv,f,[x for x in want if x[0]=="product"])
    def mlp(s,L,S_,Y,V,Yv,f,want): super().mlp(L,S_,Y,V,Yv,f,[x for x in want if x[0]==cont])
if __name__=="__main__":
    a=ca.parse_args(["--model",ID,"--revision",REV,"--device","mps","--threads","4","--cache",str(C),"--calib","32","--kl-windows","2","--no-float","--bpw",rate,"--candidates","product,neurons","--out",str(S/"w"),"--tag",f"{w}_{cont[0]}{rate}"])
    m=B(a)
    try: m.run()
    finally: shutil.rmtree(m.tmp,ignore_errors=True)
