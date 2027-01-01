# global stage: scale shifts and trajectories
import re,numpy as np,torch
from pathlib import Path
from safetensors.torch import load_file
R=Path.home()/"llvq-sub1bit-runs"
for b in ("0.5","0.75","1.0","1.5","2.0"):
    t=(R/f"CR_b{b}_s0_g512.log").read_text()
    tr=[float(x) for x in re.findall(r"held-out KL ([\d.]+),",t)]; k0=float(re.search(r"step 0: held-out KL ([\d.]+)",t).group(1))
    acc={}
    for L in range(28):
        A=load_file(R/f"CR_b{b}_s0/recon/block_{L:02d}.safetensors"); B=load_file(R/f"CR_b{b}_s0_g512/recon/block_{L:02d}.safetensors")
        for k in A:
            n=k.split(".")[-2]
            if A[k].ndim==2:
                x,y=A[k].double(),B[k].double(); g=float((x*y).sum()/(x*x).sum()); d=float((y-x).square().sum()/(x*x).sum())**.5
            else:
                x,y=A[k].double(),B[k].double(); g=float((y/x).mean()); d=float((y/x-1).square().mean())**.5
            acc.setdefault(n,[]).append((g,d))
    print(b,"traj/K0",k0,[round(x/k0,3) for x in tr],"\n    mean gain (rms move):"," ".join(f"{n} {np.mean([v[0] for v in a]):.4f}({np.mean([v[1] for v in a]):.4f})" for n,a in acc.items()))
