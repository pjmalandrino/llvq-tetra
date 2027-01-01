"""20 validation windows of 2,048 (as theory/val20.py, first position exact): J_mlp, J_attn, SEQ_mlp."""
import sys; p="/Users/pjmalandrino/llvq-sub1bit-runs/theory/"; sys.path.insert(0,p)
s=open(p+"val20d.py").read(); i=s.index("for p in sorted((H/\"untrained\"/d)"); exec(s[:i])
W0={(L,t):m.layers[L].get_submodule(ch.PATHS[t]).weight.data for L in range(n) for t in ch.PATHS}
def reset():
    for (L,t),x in W0.items(): m.layers[L].get_submodule(ch.PATHS[t]).weight.data=x
for g in ("mlp","attn"):
    reset(); [put(q) for q in sorted((H/"untrained"/d).glob(f"*.{g}.coded.safetensors"))]; sc("J_"+g,0)
reset(); [put(q) for q in sorted((H/"untrained"/d).glob("*.mlp.coded.safetensors"))]
[put(q) for q in sorted(Path(f"/Users/pjmalandrino/llvq-sub1bit-runs/theory2/seqm_{which}").glob("*.safetensors"))]; sc("SEQ_mlp",0)
