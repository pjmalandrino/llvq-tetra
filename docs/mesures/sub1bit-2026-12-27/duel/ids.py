"""token ids: the shared cache if present, else duel/cache. The test split is refused."""
import numpy as np
from pathlib import Path
import sandbox as sb
from gq import MOD
R=Path("/Users/pjmalandrino/llvq-sub1bit-runs")
def ids_(w,split):
    assert split in ("train","validation"); f=f"ids_{MOD[w][1][:12]}_{split}.npy"
    for d in (R/"cache",R/"duel/cache"):
        if (d/f).exists(): return np.load(d/f)
    return sb.split_ids(*MOD[w],split,R/"duel/cache")
