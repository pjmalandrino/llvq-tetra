"""Draws fit_lot.json once: 8 train chunks, by rule, no random choice left. Token ids only: no model, no outcome array is opened. usage: draw_fit.py
Rule: the END of the default_rng(11) order (as ../N/ and ../P/), outside its first 240, the default_rng(0) sets of ../P/draw.py, every train list of every lots.json and lot.json, and ../N/lot.json. The first 8 that remain."""
import json, hashlib, sys; from pathlib import Path
import numpy as np
RUNS = Path("/Users/pjmalandrino/llvq-sub1bit-runs"); GD = RUNS / "theory10/derive2/G"; T = 1024
ids = np.load(RUNS / "cache/ids_da87bfb608c1_train.npy", mmap_mode="r"); n = len(ids) // 2048; cal = ids[:n * 2048].reshape(n, 2048)
lot = json.loads((GD.parent / "N/lot.json").read_text()); assert hashlib.sha256(cal[np.array(lot["chunks"])][:, :T].astype(np.int64).tobytes()).hexdigest() == lot["sha256"], "not the grid of N/lot.json"
p11, p0 = np.random.default_rng(11).permutation(n), np.random.default_rng(0).permutation(n); used = {*p11[:240].tolist(), *p0[:32].tolist(), *p0[-2:].tolist()}
def scan(o):
    if not isinstance(o, dict): return
    if o.get("split") == "train": used.update(o["chunks"])
    for k, v in o.items():
        if k == "train_chunks": used.update(c for x in v.values() for c in x)
        else: scan(v)
files = sorted({p for d in ("theory*", "autoquant") for f in ("lots.json", "lot.json") for p in RUNS.glob(f"{d}/**/{f}")}); rel = [str(p.relative_to(RUNS)) for p in files]
assert set(lot["excluded_from"]) | {"theory10/derive2/N/lot.json"} <= set(rel)
for p in files: scan(json.loads(p.read_text()))
ch = [int(c) for c in p11[::-1] if int(c) not in used][:8]; assert not set(ch) & set(lot["chunks"]) and len(set(ch)) == 8
out = GD / "fit_lot.json"; assert not out.exists(), "fit_lot.json exists"
out.write_text(json.dumps(dict(split="train", chunks=ch, tokens="0..1023 of each 2,048-token chunk", sha256=hashlib.sha256(cal[np.array(ch)][:, :T].astype(np.int64).tobytes()).hexdigest(), rule="draw_fit.py", excluded_from=rel), indent=1)); print(out.read_text())
