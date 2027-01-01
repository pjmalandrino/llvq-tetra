"""Is ROT the error of a more damped metric? The real coder on gate of 4 blocks with H + lam * mean diag * I handed to it; original model, 4 train windows, CPU."""
import re
from pathlib import Path
src=(Path(__file__).parent/"check_geom3.py").read_text(); exec(src[:src.index("# 1. the wrapped")])
tmp=Path(tempfile.mkdtemp()); sb.pin_matquant(tmp); rng=np.random.default_rng(0)
print("block lam_added | Fro2 over lam 0 | tr(eHeT) over lam 0 | Fro2 once scaled to equal tr(eHeT) || ROT Fro2 at equal tr(eHeT)")
for L in BLOCKS:
    H=g.hessian_with_mean(None,iter(seen[L,"in"])); I=np.sort(rng.permutation(3072)[:1482]); W=model.layers[L].mlp.gate_proj.weight.detach().numpy()[I].astype(np.float64); ref=None
    for lam in (0,.1,1,10,1000):
        G=H+lam*np.trace(H)/1024*np.eye(1024); n=f"L{L}.gate.K"; st=sb.Stage({},G,(0,f"L{L}",n),tmp,4,0)
        e=st.matquant("tetra",{n:sb.pad_input(W,G)})[n][0][:,:1024].astype(np.float64)-W; f,q=(e*e).sum(),g1.energy(e,H)
        if ref is None: ref=(f,q); rot=g.transform("ROT",n,e,H)[1]["fro2_ratio"]
        print(f"{L:3d} {lam:7} | {f/ref[0]:.3f} | {q/ref[1]:.3f} | {f/ref[0]/(q/ref[1]):.3f} || {rot:.3f}",flush=True)
