"""Decisive test: seqdose_q.py with the ORIGINAL attention in block 0 only (everything else compressed), then E0' and SEQ' on the runs' 20 validation windows.
If the family gap is the 0.6B's block-0 attention, SEQ'/E0' must come to SmolLM2's 0.85; if the 0.6B's neurons are better repairers everywhere it stays near 0.62."""
import sys; p="/Users/pjmalandrino/llvq-sub1bit-runs/theory/"; sys.path.insert(0,p)
D="/Users/pjmalandrino/llvq-sub1bit-runs/theory2/"; s=open(p+"seqdose_q.py").read()
s=s.replace('for g in ("mlp","attn")','for g in (("mlp","attn") if L else ("mlp",))')
for a,b in (('H/"seqd_q"',f'Path("{D}seq0_q")'),('H/f"seqd_q/',f'Path("{D}")/f"seq0_q/'),('H/"seqd_q.npz"',f'"{D}seq0_q.npz"'),('H/"seqd_tmp"',f'Path("{D}tmp0_q")')):
    assert s.count(a)==1,a; s=s.replace(a,b)
exec(compile(s,"seqno0","exec")); del m,org
sys.argv=["x","q"]; v=open(p+"val20d.py").read(); exec(v[:v.index("for p in sorted((H/\"untrained\"/d)")])
for q_ in sorted((H/"untrained"/d).glob("*.coded.safetensors")):
    if not q_.name.startswith("00.attn"): put(q_)
sc("E0 without attn0",0)
for q_ in sorted(Path(D+"seq0_q").glob("*.safetensors")): put(q_)
sc("SEQ without attn0",0)
