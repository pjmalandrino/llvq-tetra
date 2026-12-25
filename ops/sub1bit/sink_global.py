"""global_tune.py on a model whose first position is stored (sink.py). Same options; the constants come from <recon>/../sink."""
import argparse, os, sys
from pathlib import Path
sys.dont_write_bytecode=True; sys.path.insert(0,str(Path(__file__).resolve().parent)); os.environ["HF_HUB_OFFLINE"]="1"
_p=argparse.ArgumentParser(add_help=False); _p.add_argument("--threads",type=int,default=4)      # before numpy and torch are imported
for v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"): os.environ[v]=str(_p.parse_known_args()[0].threads)
import sink, global_tune as gt, shutil
load=gt.sb.load_recon
def load2(model,d):
    s=Path(d).resolve().parent/"sink"; sink.load_sink(model,s); shutil.copytree(s,Path(A.out)/"sink",dirs_exist_ok=True); return load(model,d)
gt.sb.load_recon=load2
A=gt.parse_args(sys.argv[1:]); gt.main(A)
