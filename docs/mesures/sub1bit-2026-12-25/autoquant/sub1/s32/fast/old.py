"""prices/s1.py as it is, with its output sent to FAST_OUT and its thread counts from the environment. usage: old.py attn|mlp first last"""
import os, sys, runpy
from pathlib import Path
D = Path.home() / "llvq-sub1bit-runs/autoquant/sub1/prices"; sys.path.insert(0, str(D)); import common as C
C.P = Path(os.environ["FAST_OUT"]); assert C.P.resolve() != D; [(C.P / d).mkdir(parents=True, exist_ok=True) for d in ("cells", "blocks", "tmp")]
n = int(os.environ.get("FAST_CALIB", 0)); NP = int(os.environ.get("FAST_PRICE", 16)); C.torch.set_num_threads(int(os.environ.get("TORCH_THREADS", 4)))
w, mk = C.windows, C.make_box
def windows(): cal, pr, ids = w(); C.TEST = n; return cal[:n] if n else cal, pr[:NP], ids
def make_box(*a): b = mk(*a); b.threads = int(os.environ.get("CODER_THREADS", 4)); return b
C.windows, C.make_box, C.TEST = windows, make_box, 0; runpy.run_path(str(D / "s1.py"), run_name="__main__")
