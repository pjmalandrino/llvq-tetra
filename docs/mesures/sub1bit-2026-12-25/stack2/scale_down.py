"""scale_down.py <src run> <dst run> <factor>: copy of a block-stage model with every `down` weight times the factor (it folds into down's
stored row scales, zero bits). result.json and the stored first position are copied, so the global stage reads the same account."""
import sys, shutil
from pathlib import Path
from safetensors.torch import load_file, save_file
s, d, f = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
(d / "recon").mkdir(parents=True); shutil.copytree(s / "sink", d / "sink"); shutil.copy(s / "result.json", d)
n = 0
for x in sorted((s / "recon").glob("block_*.safetensors")):
    t = load_file(str(x)); k = [k for k in t if k.endswith("mlp.down_proj.weight")]; assert len(k) == 1, k
    t[k[0]] = (t[k[0]] * f).contiguous(); save_file(t, str(d / "recon" / x.name)); n += 1
assert n == 28; print("scaled", n, "blocks by", f)
