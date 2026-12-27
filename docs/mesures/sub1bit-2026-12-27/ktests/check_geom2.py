"""Whole-product distortion of q, k, v, o after both coder calls and the recipe's own A solve and row refit, each arm, against arm ID."""
import re
from pathlib import Path
src=(Path(__file__).parent/"check_geom.py").read_text()
head=src[:src.index("tmp=Path(")].replace('want=[(3,"q"),(3,"gate"),(20,"q"),(20,"gate"),(20,"down"),(0,"k")]','want=[(L,t) for L in (3,14,26) for t in "qkvo"]')
exec(head)
tmp=Path(tempfile.mkdtemp()); sb.pin_matquant(tmp)
plain=sb.Stage.matquant; R={"q":336,"k":264,"v":264,"o":336}
print("matrix   E of the whole product: rank cut only | ID ROT SIG OFF | total error over ID | coding part (minus the cut) over ID")
for L,t in want:
    W=model.layers[L].get_submodule(sb.ch.PATHS[t]).weight.detach().numpy().copy(); h=(H[L,t]+H[L,t].T)/2; E={}
    f=sb.c_lr_mq(R[t]*2*sum(W.shape)/W.size,"tetra",48); n=f"L{L}.{t}"
    import recipe_twin as tw
    def go():
        st=sb.Stage({n:W},h,(0,f"L{L}",t),tmp,4,0); return sb.e_fit(W,f(st,[n])[n][0],h)
    def zero(stage,code,pairs):
        return {k:(np.asarray(pairs[k][0],np.float32),s) for k,(w,s) in plain(stage,code,pairs).items()}
    sb.Stage.matquant=zero; cut=go()
    for arm in g.ARMS:
        sb.Stage.matquant=plain; g.install(arm); E[arm]=go()
    sb.Stage.matquant=plain
    i=E["ID"]; print(f"{n:6s} {cut:.4f} | "+" ".join(f"{E[a]:.4f}" for a in g.ARMS)+" | "+" ".join(f"{E[a]/i:.3f}" for a in g.ARMS)+" | "+" ".join(f"{(E[a]-cut)/(i-cut):.3f}" for a in g.ARMS),flush=True)
