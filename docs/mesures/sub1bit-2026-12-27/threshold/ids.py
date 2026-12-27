"""token ids of the TRAIN split only, from the existing caches (read only). Any other split is refused."""
import numpy as np
from pathlib import Path
R=Path("/Users/pjmalandrino/llvq-sub1bit-runs")
def ids_(w,split="train"):
    from gq2 import MOD
    assert split=="train"; f=f"ids_{MOD[w][1][:12]}_train.npy"
    for d in (R/"cache",R/"synth/cache"):
        if (d/f).exists(): return np.load(d/f)
    raise SystemExit("no cached train ids for "+w)
