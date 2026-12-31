"""One evaluation function for N9 (sub-1-bit) and the AutoQuant allocations, Qwen3-0.6B-Base. Exploratory, post hoc. Nothing is selected here.
N9 lot: WikiText-2 validation chunks 0..19, 2,048 tokens, 2,047 positions a window. PILOT lot: second halves of chunks 0..63, 256 positions a window.
usage: eval_ppl.py   (GPU lock held by run_ppl.sh). Gates run first and stop the script."""
import os, sys, json, hashlib, time
from pathlib import Path
os.environ["HF_HUB_OFFLINE"] = "1"; sys.dont_write_bytecode = True
RR = Path("/Users/pjmalandrino/llvq-sub1bit-runs"); AQ = RR / "autoquant"; OUT = AQ / "ppl"
SB = Path("/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit")
sys.path.insert(0, str(AQ)); sys.path.insert(0, str(SB))
import numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(4)
import sandbox as sb, sink
from harness import load_options, MI, TY, NL, PT, REV
DEV = "mps"; t0 = time.time(); say = lambda *a: print(f"[{time.time()-t0:6.1f}]", *a, flush=True)
# ---------------------------------------------------------------- lots: only validation chunks 0..63 are ever sliced
def chunk(c, half=False):
    assert 0 <= c <= (63 if half else 19), f"chunk {c} is closed"
    a = np.load(RR / f"cache/ids_{REV[:12]}_validation.npy", mmap_mode="r"); return np.array(a[2048 * c + (1024 if half else 0):2048 * (c + 1)], np.int64)
LOT = {"N9": np.stack([chunk(c) for c in range(20)]), "PILOT": np.stack([chunk(c, True) for c in range(64)])}
assert LOT["N9"].shape == (20, 2048) and LOT["PILOT"].shape == (64, 1024)
assert hashlib.sha256(LOT["PILOT"].tobytes()).hexdigest() == json.loads((AQ / "lots.json").read_text())["PILOT"], "not the pilot lot"
POS = {"N9": np.arange(2047), "PILOT": np.arange(1, 1023, 4)}; assert len(POS["PILOT"]) == 256
# ---------------------------------------------------------------- models
def base(): return sb.ch.load_model("Qwen/Qwen3-0.6B-Base", REV).to(DEV)
def n9(s):
    g = RR / f"N9_channels_s{s}/global"; m = base(); sink.load_sink(m, g / "sink"); n = sb.load_recon(m, g / "recon"); assert n == 358, n
    assert torch.equal(m.embed_tokens.weight, REF.embed_tokens.weight); return m
def allocate(m, y):
    """y: 196 indices, 0 Tetra, 1 int4 rounded, 2 int4 GPTQ, same convention as mixwriter.py"""
    p = dict(m.named_parameters())
    with torch.no_grad():
        for (l, t), i in MI.items(): p[f"layers.{l}.{PT[t]}.weight"].copy_(O[("T", "r", "g")[y[i]]][l][t])
    return m
@torch.no_grad()
def states(m, lot): X = torch.from_numpy(LOT[lot]).to(DEV); ix = torch.from_numpy(POS[lot]).to(DEV); return [m(input_ids=x[None], use_cache=False).last_hidden_state[0, ix] for x in X]
@torch.no_grad()
def evaluate(m, lot):
    """windows x 3: mean over the positions of KL(original || model), top-1 agreement, cross-entropy"""
    E = REF.embed_tokens.weight; R = []
    if lot not in H0: H0[lot] = states(REF, lot)
    for x, h0, h in zip(LOT[lot], H0[lot], states(m, lot)):
        y = torch.from_numpy(x[POS[lot] + 1]).to(DEV); s = np.zeros(3)
        for a in range(0, len(h), 256):
            lp, lq = (h0[a:a + 256] @ E.T).log_softmax(-1), (h[a:a + 256] @ E.T).log_softmax(-1)
            v = torch.stack([(lp.exp() * (lp - lq)).sum(-1), (lp.argmax(-1) == lq.argmax(-1)).float(), F.nll_loss(lq, y[a:a + 256], reduction="none")]); s += v.cpu().double().sum(1).numpy()
        R.append(s / len(h))
    return np.array(R)
H0, RES = {}, {}
def run(name, m, lot):
    r = evaluate(m, lot); RES[f"{lot}|{name}"] = r; u = r.mean(0); say(f"{lot:5s} {name:28s} kl {u[0]:.5f} top1 {100*u[1]:.3f} ppl {np.exp(u[2]):.6f}"); np.savez(OUT / "per_window.npz", **RES); return u[0], float(np.exp(u[2]))
GATE = {}
def gate(k, got, want, tol): got = float(got); g = got / want - 1; GATE[k] = dict(got=got, want=want, rel_gap=g, tol=tol, ok=abs(g) < tol); say("GATE", k, GATE[k]); (OUT / "gates.json").write_text(json.dumps(GATE, indent=1)); assert abs(g) < tol, f"{k} FAILED"
# ---------------------------------------------------------------- gates
REF = base(); gate("G1 original, N9 lot", run("original", REF, "N9")[1], 11.817644, 1e-4); run("original", REF, "PILOT")
N9 = {s: n9(s) for s in (0, 1)}
for s, w in ((0, 19.243004), (1, 19.156826)): gate(f"G2 N9 seed {s}", run(f"N9/s{s}", N9[s], "N9")[1], w, 1e-3)
D = json.loads((AQ / "d/run0/DECISIONS.json").read_text())["alloc"] | json.loads((AQ / "d/run0/HAND.json").read_text())
for f in ("DECISIONS", "HAND"): assert (AQ / f"d/run0/{f}.sha256").read_text().split()[0] == hashlib.sha256((AQ / f"d/run0/{f}.json").read_bytes()).hexdigest()
O = load_options(0, DEV); code = lambda a: [0 if v == 0 else 1 + (a["writer"] == "g") for v in a["x"]]
NAMES = ["ref/allT", "ref/all4", "ref/all4g", "hand/mid/r"] + [f"{c}/{b}/r/{s}" for c in ("free", "prod") for b in ("low", "mid", "high") for s in ("S1", "S2")]
Y = {n: code(D[n]) for n in NAMES}; mix = json.loads((AQ / "d/run0/MIXWRITER.json").read_text())
for c in ("free", "prod"): Y[f"{c}/mid/3-option S1"] = mix[f"{c}/mid"]          # post hoc allocations, not in DECISIONS.json
Q = base()
for n, kl, ppl in (("free/mid/r/S1", .49731299420818686, 22.30413350217892), ("ref/allT", 1.143198985606432, 42.139760881134364), ("hand/mid/r", .6878791442140937, 26.60347478386934)):
    a, b = run(n, allocate(Q, Y[n]), "PILOT"); gate(f"G3 {n} kl", a, kl, 2e-3); gate(f"G3 {n} ppl", b, ppl, 2e-3)
say("all gates pass")
# ---------------------------------------------------------------- readings
for s in (0, 1): run(f"N9/s{s}", N9[s], "PILOT")
for n in Y: run(n, allocate(Q, Y[n]), "N9")
(OUT / "allocations.json").write_text(json.dumps({n: [int(v) for v in y] for n, y in Y.items()})); say("done", torch.mps.driver_allocated_memory() / 1e9, "GB")
