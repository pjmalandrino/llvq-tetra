"""seqdose_{q,s}.py with the ORIGINAL attention: MLP groups alone compressed, down re-solved in sequence. Then on the runs' 20 validation windows:
J_mlp (no repair) and SEQ_mlp. If MLP damage is not repairable by later kept neurons, SEQ_mlp = J_mlp. usage: seqmlp.py q|s"""
import sys; w=sys.argv[1]; p="/Users/pjmalandrino/llvq-sub1bit-runs/theory/"; sys.path.insert(0,p)
s=open(p+f"seqdose_{w}.py").read()
assert s.count('for g in ("mlp","attn")')==1; s=s.replace('for g in ("mlp","attn")','for g in ("mlp",)')
D=f"/Users/pjmalandrino/llvq-sub1bit-runs/theory2/"
for a,b in ((f'H/"seqd_{w}"',f'Path("{D}seqm_{w}")'),(f'H/f"seqd_{w}/',f'Path("{D}")/f"seqm_{w}/'),(f'H/"seqd_{w}.npz"',f'"{D}seqm_{w}.npz"'),('H/"seqd_tmp"',f'Path("{D}tmp_{w}")')):
    assert s.count(a)==1,a; s=s.replace(a,b)
exec(compile(s,"seqmlp","exec"))
