"""Draws lot.json and quads.json once, by rule and seed. CPU, token ids and panels.json only: no model, no score, no outcome array is opened.
usage: draw.py lot | quads"""
import os, sys; os.environ["DEV"] = "cpu"
from pcommon import *
SEED = 20261231; STRATA = (("S0", 1, 1), ("S1", 2, 8), ("S2", 9, 24), ("S3", 25, 55))
def lot():
    """same convention as N/dose.py: the END of the default_rng(11) order, outside its first 240 (bench, calibrations, pilots), the default_rng(0) sets, every lots.json and every lot.json"""
    sys.path.insert(0, str(RUNS / "theory5")); from lib import sb, R, MODELS
    f = f"ids_{MODELS['q'][1][:12]}_train.npy"; ids = next(np.load(d / f) for d in (R / "cache", R / "duel/cache") if (d / f).exists()); cal = sb.grid(ids, 2048); n = len(cal)
    p11, p0 = np.random.default_rng(11).permutation(n), np.random.default_rng(0).permutation(n); used = set(p11[:240].tolist()) | set(p0[:32].tolist()) | set(p0[-2:].tolist()); files = []
    def scan(o, tr=False):
        if tr: used.update(int(c) for v in (o.values() if isinstance(o, dict) else [o]) for c in v); return
        if isinstance(o, dict):
            if o.get("split") == "train": used.update(int(c) for c in o["chunks"])
            for k, v in o.items(): scan(v, k == "train_chunks")
    G = sorted({*RUNS.glob("theory*/**/lots.json"), *RUNS.glob("theory*/**/lot.json"), *RUNS.glob("autoquant/**/lots.json"), *RUNS.glob("autoquant/**/lot.json")})
    for g in G: scan(json.loads(g.read_text())); files.append(str(g.relative_to(RUNS)))
    assert "theory10/derive2/N/lot.json" in files; ch = [int(c) for c in p11[::-1] if int(c) not in used][:16]; x = cal[np.array(ch)][:, :1024].astype(np.int64); nl = set(json.loads((ND / "lot.json").read_text())["chunks"]); assert not nl & set(ch) and len(set(ch)) == 16
    o = PD / "lot.json"; assert not o.exists(), "lot.json exists"; o.write_text(json.dumps(dict(split="train", chunks=ch, tokens="0..1023 of each 2,048-token chunk", sha256=hashlib.sha256(x.tobytes()).hexdigest(), rule="last chunks of the default_rng(11) order not used elsewhere", excluded_from=files, free_left=n - len(used)), indent=1)); print(o.read_text())
RULE = ("Each stratum has 6 quadruplets: 2 of four MLPs; 2 of two attentions (a, d) and two MLPs (b, c) whose shallowest group is an attention; 2 of the same kind whose shallowest group is an MLP. "
        "S0 (group 1 is in the quadruplet) cannot start with an attention: 3 of four MLPs and 3 mixed. a and d have the same type, b and c too, so the four allocations restore equal bytes. "
        "Draw: a, b, c, d by default_rng(seed).choice without replacement inside their types, as in interact.py's design; a draw is kept if it falls in the cell being filled, shares at most 2 of its 4 groups with each of the 18 old quadruplets (noise ones included) "
        "and with each new one already kept. Then 3 context groups, uniform among the 51 others, are restored; the 48 remaining groups stay coded at .5 b/w. No KL, contrast or window is read.")
def quads():
    old = json.loads((TH / "interact/panels.json").read_text()); OQ = [frozenset(q["q"].values()) for q in old["quads"]]; assert len(OQ) == 18; MLP, ATT = list(range(1, 56, 2)), list(range(2, 55, 2)); inc = old["bytes"]; b_ = lambda S: sum(inc["orig"][str(g)] - inc["A"][str(g)] for g in S); rng = np.random.default_rng(SEED); out = []; tries = 0
    for s, lo, hi in STRATA:
        for cell, n in (("MMMM", 3 if s == "S0" else 2), ("AMMA first A", 0 if s == "S0" else 2), ("AMMA first M", 3 if s == "S0" else 2)):
            got = 0
            while got < n:
                tries += 1
                if cell == "MMMM": a, b, c, d = (int(x) for x in rng.choice(MLP, 4, replace=False))
                else: a, d = (int(x) for x in rng.choice(ATT, 2, replace=False)); b, c = (int(x) for x in rng.choice(MLP, 2, replace=False))
                k0 = min(a, b, c, d); S = frozenset((a, b, c, d))
                if not lo <= k0 <= hi or (cell == "AMMA first A" and k0 % 2) or (cell == "AMMA first M" and k0 % 2 == 0) or any(len(S & x) >= 3 for x in OQ + [frozenset(q["q"].values()) for q in out]): continue
                T = sorted(int(x) for x in rng.choice([g for g in range(1, 56) if g not in S], 3, replace=False)); q = dict(a=a, b=b, c=c, d=d); got += 1
                assert len({b_(T + [q[x], q[y]]) for x, y in ("ab", "ac", "bd", "cd")}) == 1; out.append(dict(id=f"n{len(out):02d}", stratum=s, cell=cell, q=q, first=k0, T=T))
    H1 = [out[6 * i + j]["id"] for i, j in enumerate((0, 2, 4, 2))]                                                          # one panel a stratum also at h = .1, positions fixed here: one of each cell and one more
    o = PD / "quads.json"; assert not o.exists(), "quads.json exists"; o.write_text(json.dumps(dict(seed=SEED, rule=RULE, strata={s: [lo, hi] for s, lo, hi in STRATA}, draws_tried=tries, h01=H1, quads=out), indent=1)); [print(p) for p in out]; print("h = .1 on", H1, "| draws tried", tries)
if __name__ == "__main__": dict(lot=lot, quads=quads)[sys.argv[1]]()
