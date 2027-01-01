"""Draws lot2.json once: 16 train chunks, by rule, no random choice left. Token ids only: no model, no outcome array is opened. usage: draw_lot2.py
Rule: that of ../G/draw_fit.py, continued. The END of the default_rng(11) order, outside its first 240, the default_rng(0) sets of ../P/draw.py, every train list of every lots.json and lot.json, ../N/lot.json.
Two exclusions are added: ../G/fit_lot.json, and the 128 calibration chunks of the .970 b/w build (autoquant/sub1/build/gate/uniform28), so that the same lot can serve on that container. The first 16 that remain."""
import json, hashlib; from pathlib import Path
import numpy as np
RUNS = Path("/Users/pjmalandrino/llvq-sub1bit-runs"); VD = RUNS / "theory10/derive2/V"; D2 = VD.parent; T = 1024; H = lambda x: hashlib.sha256(x.astype(np.int64).tobytes()).hexdigest()
ids = np.load(RUNS / "cache/ids_da87bfb608c1_train.npy", mmap_mode="r"); n = len(ids) // 2048; cal = ids[:n * 2048].reshape(n, 2048)
lot, fit = (json.loads((D2 / f).read_text()) for f in ("N/lot.json", "G/fit_lot.json"))
for r in (lot, fit): assert r["split"] == "train" and H(cal[np.array(r["chunks"])][:, :T]) == r["sha256"], "not the grid of the earlier lots"
p11, p0 = np.random.default_rng(11).permutation(n), np.random.default_rng(0).permutation(n); used = {*p11[:240].tolist(), *p0[:32].tolist(), *p0[-2:].tolist()}
def scan(o):
    if not isinstance(o, dict): return
    if o.get("split") == "train": used.update(o["chunks"])
    for k, v in o.items():
        if k == "train_chunks": used.update(c for x in v.values() for c in x)
        else: scan(v)
files = sorted({p for d in ("theory*", "autoquant") for f in ("lots.json", "lot.json", "fit_lot.json") for p in RUNS.glob(f"{d}/**/{f}")}); rel = [str(p.relative_to(RUNS)) for p in files]
assert set(fit["excluded_from"]) | set(lot["excluded_from"]) | {"theory10/derive2/G/fit_lot.json"} <= set(rel)
for p in files: scan(json.loads(p.read_text()))
extra = "autoquant/sub1/build/gate/uniform28/result.json"; hand = json.loads((RUNS / extra).read_text())["calib_window_indices"]; assert len(hand) == 128 and set(p0[:32].tolist()) <= set(hand); used.update(hand)
ch = [int(c) for c in p11[::-1] if int(c) not in used][:16]; free = n - len(used); assert len(set(ch)) == 16 and not set(ch) & (set(lot["chunks"]) | set(fit["chunks"]) | set(hand))
out = VD / "lot2.json"; assert not out.exists(), "lot2.json exists"
out.write_text(json.dumps(dict(split="train", chunks=ch, tokens="0..1023 of each 2,048-token chunk", sha256=H(cal[np.array(ch)][:, :T]), rule="draw_lot2.py", excluded_from=rel + [extra], free_before=free), indent=1)); print(json.dumps(json.loads(out.read_text())))
