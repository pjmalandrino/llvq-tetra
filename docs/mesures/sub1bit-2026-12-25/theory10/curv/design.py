"""panel subsets and R-E contexts, drawn before the seal; uses yesterday's known C and SE (table.csv), no new data"""
import csv, json, hashlib, numpy as np
from pathlib import Path
IT = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/interact"); TOP = Path(__file__).parent; PAN = json.loads((IT / "panels.json").read_text()); pp = {p["id"]: p for p in PAN["panels"]}
z = {r["panel"]: abs(float(r["C_real"])) / float(r["C_se"]) for r in csv.DictReader(open(IT / "table.csv")) if r["anchor"] == "A"}; order = sorted(z, key=lambda i: -z[i]); beyond = [i for i in order if z[i] > 2]
sub = []; 
for i in order:
    if pp[i]["quad"] not in [pp[j]["quad"] for j in sub]: sub.append(i)
S8, S6 = sub[:8], sub[:6]; rng = np.random.default_rng(20261230); ctx = []
for i in S8:
    qd = PAN["quads"][pp[i]["quad"]]; q = qd["q"]; half = qd["T"]["half"]; na = sum(g % 2 == 0 for g in half); A = [g for g in range(2, 56, 2) if g not in q.values()]; M = [g for g in range(1, 56, 2) if g not in q.values()]; seen = {tuple(half)}; k = 0
    while k < 3:
        T = tuple(sorted(int(x) for x in np.concatenate([rng.choice(A, na, replace=False), rng.choice(M, 27 - na, replace=False)])))
        if T in seen: continue
        seen.add(T); k += 1; inc = PAN["bytes"]; b = lambda T_: sum(inc["orig"][str(g)] - inc["A"][str(g)] for g in T_); assert b(T) == b(half); ctx.append(dict(id=f"q{pp[i]['quad']:02d}r{k}", quad=pp[i]["quad"], q=q, T=list(T), overlap_with_half=len(set(T) & set(half)), restored_bytes=b(T)))
J = dict(beyond=beyond, others=[i for i in pp if i in z and z[i] <= 2], S8=S8, S6=S6, W1=[i for i in beyond if pp[i]["menu"] == "M1"] + [i for i in S6 if pp[i]["menu"] == "M2"], RE=ctx); (TOP / "sets.json").write_text(json.dumps(J, indent=1)); print({k: v for k, v in J.items() if k != "RE"}); print([(c["id"], c["overlap_with_half"]) for c in ctx])
