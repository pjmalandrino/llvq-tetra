#!/usr/bin/env python3
"""Second visit of a built arm. Blocks in order; at each one the numbers stored beside the codes (row scales of `o` and `down`, input
scales of `o`, column scales of `down` held by the rows of `up`) take ONE damped Gauss-Newton step on KL(original || assembled model),
with the blocks before it already readjusted and the blocks after it as the first build left them. Every code, norm, kept channel and
neuron, and the stored first position stay. Same bits: each of these scales is already billed at 16 bits by the build's account.

  readjust.py --run ARM_DIR --out DIR [--budget-min M | --windows N] [--tail real|original] [--blocks 2-27] [--null]
ARM_DIR: --out of recipe_alloc.py --save-recon, or the DIR of an earlier pass. DIR is readable by eval_lots.py.
Data: WikiText-2 train. Step: the build's own calibration windows. Damping and acceptance: 8 other windows. Audit: 4 more, read only.
--null writes the arm back and must be bit-identical. Validation chunks 0 to 19 are read once at the end (the build's own gate line)."""
import argparse, json, os, shutil, sys, time
from pathlib import Path
A = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
A.add_argument("--run", type=Path, required=True); A.add_argument("--out", type=Path, required=True); A.add_argument("--blocks", default="2-27")
A.add_argument("--windows", type=int, default=48); A.add_argument("--budget-min", type=float, help="choose --windows from timed passes at both ends")
A.add_argument("--fisher", type=int, default=32, help="step windows that also give the curvature"); A.add_argument("--select", type=int, default=8); A.add_argument("--audit", type=int, default=4)
A.add_argument("--stride", type=int, default=4); A.add_argument("--tail", choices=("real", "original"), default="real"); A.add_argument("--null", action="store_true")
A.add_argument("--no-ppl", action="store_true"); A.add_argument("--device", default="mps"); A.add_argument("--threads", type=int, default=4); A.add_argument("--seed", type=int, default=0)
a = A.parse_args()
os.environ["HF_HUB_OFFLINE"] = "1"; sys.dont_write_bytecode = True
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = str(a.threads)
sys.path.insert(0, "/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit")
import sandbox as sb, sink as sk, global_tune as gt  # noqa: E402  (before numpy)
import numpy as np, torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
torch.set_num_threads(a.threads)
MODEL, REV, T, START = "Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd", 2048, 3
CACHE = Path.home() / "llvq-sub1bit-runs/autoquant/sub1/build/cache"; DEV = a.device; T0 = time.perf_counter()
GRID = (30., 10., 3., 1., .3, .1, .03, .01)        # damping, in mean curvatures; walked from the shortest step, stopped after two rises
a.out.mkdir(parents=True); LOG = open(a.out / "log.txt", "a")
def say(s):
    for f in (sys.stdout, LOG): print(f"[{time.perf_counter() - T0:7.1f}] {s}", file=f, flush=True)
def sync(): DEV == "mps" and torch.mps.synchronize()
for d in ("sink", "channels"): shutil.copytree(a.run / d, a.out / d)
(a.out / "recon").mkdir()

# ---------------------------------------------------------------- models and windows
def load():
    m = sb.ch.load_model(MODEL, REV).to(DEV)
    for p in m.parameters(): p.requires_grad_(False)
    return m
ids = np.load(CACHE / f"ids_{REV[:12]}_train.npy"); g = sb.grid(ids, T); order = np.random.default_rng(a.seed).permutation(len(g))
fitw, selw, audw = order[:124], order[144:144 + a.select], order[144 + a.select:144 + a.select + a.audit]      # 124-127: the build's holdout; 128-143: the price windows
org, net = load(), load(); head = net.embed_tokens.weight
sk.load_sink(net, a.run / "sink"); assert sb.load_recon(net, a.run / "recon") == 358
pe = net.rotary_emb(head[None, :1], torch.arange(T, device=DEV)[None])
run = lambda b, x: b(x, attention_mask=None, position_embeddings=pe)
def through(layers, x):
    for b in layers: x = run(b, x)
    return x
@torch.no_grad()
def states(m, w): return torch.cat([m.norm(through(m.layers, m.embed_tokens(torch.from_numpy(x[None]).to(DEV)))) for x in w])
def save(L): save_file({f"layers.{L}.{k}": p.detach().contiguous().cpu() for k, p in net.layers[L].named_parameters()}, str(a.out / f"recon/block_{L:02d}.safetensors"))
B0, B1 = map(int, a.blocks.split("-")); assert START - 1 <= B0 <= B1 < len(net.layers), "blocks 0 and 1 carry a first position that is not stored"
for L in range(len(net.layers)):
    if a.null: save(L)
    elif not B0 <= L <= B1: f = f"recon/block_{L:02d}.safetensors"; os.symlink((a.run / f).resolve(), a.out / f)      # not visited: the arm's own file
if a.null: say("null: the arm written back"); raise SystemExit(0)
W = {"fit": g[fitw], "sel": g[selw], "aud": g[audw]}
with torch.no_grad(): H = {k: torch.cat([through(net.layers[:B0], net.embed_tokens(torch.from_numpy(x[None]).to(DEV))) for x in W[k]]) for k in ("sel", "aud")}
REF = {k: states(org, W[k]) for k in ("sel", "aud")}
if a.tail == "original":                           # as the build's dose saw it: original weights, constants of the original stored
    C = sk.constants(org, np.random.default_rng([a.seed, 2]).choice(ids, 2048), net.rotary_emb(head[None, :1], torch.zeros(1, 1, dtype=torch.long, device=DEV)))
def tail_of(L):
    return net.layers[L + 1:] if a.tail == "real" else org.layers[L + 1:]

# ---------------------------------------------------------------- one block
class Taps:
    """the input of each writer, and a zero added to its output, whose gradient is the gradient at that place of the stream"""
    def __init__(s, b): s.m = {"o": b.self_attn.o_proj, "down": b.mlp.down_proj}
    def __enter__(s):
        s.z, s.e, s.h = {}, {}, []
        for t, m in s.m.items():
            def hook(_m, x, y, t=t): s.z[t] = x[0][0].detach(); s.e[t] = torch.zeros_like(y, requires_grad=True); return y + s.e[t]
            s.h.append(m.register_forward_hook(hook))
        return s
    def __exit__(s, *_): [h.remove() for h in s.h]
RNG = torch.Generator().manual_seed(1000 + a.seed)
def label_grad(p):
    """d log p(label) / d h, the label drawn from the student: its covariance is the curvature of the KL"""
    out = torch.empty_like(p)
    for s in range(0, T, 128): q = torch.softmax(p[s:s + 128] @ head.T, -1); out[s:s + 128] = head[torch.multinomial(q.cpu(), 1, generator=RNG)[:, 0].to(DEV)] - q @ head
    return out
def features(P, d, z):
    "a token's derivative along each relative scale: o rows, o columns, down rows, down columns"
    return torch.cat([f for t in d for W, I in (P[t],) for f in (d[t] * (z[t][:, I] @ W.T), (d[t] @ W) * z[t][:, I])], 1)
def collect(L, x, ref, S, P, fisher):
    b = net.layers[L]
    with torch.enable_grad():
        with Taps(b) as tap: y = run(b, x)
        h = net.norm(through(tail_of(L), y))[0]
    k, gh = gt.kl_grad(h.detach(), ref, head, True); es = [tap.e[t] for t in P]
    back = lambda g, keep: dict(zip(P, (d[0] for d in torch.autograd.grad(h, es, g, retain_graph=keep))))
    S["g"] = S.get("g", 0.) + features(P, back(gh * T, fisher), tap.z).sum(0).cpu().double() / T; S["n"] = S.get("n", 0) + 1
    if fisher: f = features(P, back(label_grad(h.detach()), False), tap.z); S["Q"] = S.get("Q", 0.) + (f.T @ f).cpu().double() / T; S["f"] = S.get("f", 0) + 1
    return k
def places(L): return {t: (m.weight[:, I], I) for t, m in (("o", net.layers[L].self_attn.o_proj), ("down", net.layers[L].mlp.down_proj)) for I in (torch.nonzero(m.weight.abs().sum(0))[:, 0],)}
@torch.no_grad()
def kl(L, k):
    b, tl = net.layers[L], tail_of(L)
    return np.array([gt.kl_grad(net.norm(through(tl, run(b, x[None])))[0, ::a.stride], r[::a.stride], head, False)[0] for x, r in zip(H[k], REF[k])])
@torch.no_grad()
def local(L, want):
    "relative squared error of the block output on the audit windows, first position out"
    return float(np.mean([float(((run(net.layers[L], x[None])[0] - y)[1:].square().sum(1) / y[1:].square().sum(1)).mean()) for x, y in zip(H["aud"], want)]))
def visit(L, streams):
    t0 = time.perf_counter(); b = net.layers[L]; P = places(L); S = {}; row = {"block": L}; o, up, down = b.self_attn.o_proj.weight, b.mlp.up_proj.weight, b.mlp.down_proj.weight
    fit = [collect(L, x[None], r, S, P, i < a.fisher) for i, (x, r) in enumerate(zip(streams, REF["fit"]))]; sync(); t1 = time.perf_counter()
    old = [w.detach().clone() for w in (o, up, down)]; g, Q = S["g"] / S["n"], S["Q"] / S["f"]; Q = (Q + Q.T) / 2; mean = float(Q.diagonal().mean()); size = [n for t in P for n in P[t][0].shape]
    def put(th):
        ro, co, rd, cd = torch.split((1 + th).float().to(DEV), size)
        for w, x in zip((o, up, down), old): w.copy_(x)
        o.mul_(ro[:, None]); o[:, P["o"][1]] *= co; down.mul_(rd[:, None]); up[P["down"][1]] *= cd[:, None]
    k0, a0, l0 = kl(L, "sel"), kl(L, "aud"), local(L, CLEAN); tried, steps, rises = {}, {}, 0
    for lam in GRID:
        steps[lam] = -torch.cholesky_solve(g[:, None], torch.linalg.cholesky(Q + lam * mean * torch.eye(len(Q), dtype=Q.dtype)))[:, 0]
        put(steps[lam]); tried[lam] = float(kl(L, "sel").mean()); rises = rises + 1 if tried[lam] > min(tried.values()) else 0
        if rises == 2: break
    lam = min(tried, key=tried.get); keep = not tried[lam] < k0.mean(); th = torch.zeros_like(g) if keep else steps[lam]; put(th); a1 = kl(L, "aud")
    row |= dict(kept=keep, damping=lam, predicted=float(g @ th + th @ Q @ th / 2), largest=float(th.abs().max()), fit_kl=float(np.mean(fit)), select={"before": float(k0.mean()), **{str(k): v for k, v in tried.items()}},
                audit=[a0.tolist(), a1.tolist()], local=[l0, local(L, CLEAN)], seconds=dict(gradients=t1 - t0, rest=time.perf_counter() - t1))
    say(f"block {L}: {'KEPT AS BUILT' if keep else f'damping {lam}'}; select KL {k0.mean():.5f} -> {min(tried[lam], k0.mean()):.5f} (predicted {row['predicted']:+.5f}); audit {a0.mean():.5f} -> {a1.mean():.5f}; "
        f"local error {l0:.5f} -> {row['local'][1]:.5f}; largest change {row['largest']:.2f}; " + " ".join(f"{k} {v:.1f}" for k, v in row["seconds"].items()) + " s")
    return row

# ---------------------------------------------------------------- the pass
if a.tail == "original":
    for L, b in enumerate(org.layers):             # after REF is read: from here on `org` holds the stored first position
        if L >= START - 1: b.sink = sk.Store(C[L][0] if L >= START else None, C[L][1] if L >= START else None, C[L][2]); sk.install(b)
with torch.no_grad(): CLEAN = torch.cat([through(org.layers[:B0], org.embed_tokens(torch.from_numpy(x[None]).to(DEV))) for x in W["aud"]])
n = a.windows
if a.budget_min:                                   # timed passes at each end; the rest of a block is taken as 30 s, estimated
    REF["fit"] = states(org if a.tail == "real" else net, W["fit"][:1]); cost = []       # the reference's values do not matter for a time
    for L in (B0, B1):
        x = through(net.layers[B0:L], through(net.layers[:B0], net.embed_tokens(torch.from_numpy(W["fit"][:1]).to(DEV)))); P = places(L)
        for f in (True, True, False): sync(); t = time.perf_counter(); collect(L, x, REF["fit"][0], {}, P, f); sync(); cost.append(time.perf_counter() - t)
    nb = B1 - B0 + 1; both, one = (cost[1] + cost[4]) / 2, (cost[2] + cost[5]) / 2; left = 60 * a.budget_min - (time.perf_counter() - T0) - 30 * nb
    n = int(np.clip((left / nb - a.fisher * (both - one)) / one, a.fisher, 124)); say(f"step window {both:.2f} s with curvature, {one:.2f} s without, mean of blocks {B0} and {B1}: {n} windows for {a.budget_min} min; expected end at {(time.perf_counter() - T0) / 60 + nb * (30 + n * one + a.fisher * (both - one)) / 60:.0f} min")
assert a.fisher <= n <= 124
if a.tail == "original": org_plain = load(); REF["fit"] = states(org_plain, W["fit"][:n]); del org_plain
else: REF["fit"] = states(org, W["fit"][:n])
with torch.no_grad(): X = torch.cat([through(net.layers[:B0], net.embed_tokens(torch.from_numpy(x[None]).to(DEV))) for x in W["fit"][:n]])
say(f"arm {a.run}, tail {a.tail}, blocks {B0}-{B1}, {n} windows for the step, {a.fisher} for its curvature, {a.select} to choose, {a.audit} for audit"); rows = []
@torch.no_grad()
def whole(first):
    "KL of the assembled model, whatever --tail says, on the selection and the audit windows"
    return {k: [gt.kl_grad(net.norm(through(net.layers[first:], x[None]))[0, ::a.stride], r[::a.stride], head, False)[0] for x, r in zip(H[k], REF[k])] for k in ("sel", "aud")}
WHOLE = [whole(B0)]
for L in range(B0, B1 + 1):
    with torch.no_grad(): CLEAN = torch.cat([run(org.layers[L], x[None]) for x in CLEAN])
    rows.append(visit(L, X)); save(L)
    with torch.no_grad():
        for s in (X, *H.values()):
            for i in range(len(s)): s[i:i + 1] = run(net.layers[L], s[i:i + 1])
    (a.out / "readjust.json").write_text(json.dumps(dict(args={k: str(v) for k, v in vars(a).items()}, windows=n, fit=fitw[:n].tolist(), select=selw.tolist(), audit=audw.tolist(), rows=rows), indent=1))
    DEV == "mps" and torch.mps.empty_cache()
WHOLE.append(whole(B1 + 1)); say("assembled model, before -> after: " + ", ".join(f"{k} {np.mean(WHOLE[0][k]):.5f} -> {np.mean(WHOLE[1][k]):.5f}" for k in WHOLE[0]))
J = json.loads((a.out / "readjust.json").read_text()); J["whole"] = WHOLE; (a.out / "readjust.json").write_text(json.dumps(J, indent=1))
# the bits: o and down keep their codes up to row and column scales, up up to row scales, everything else is the same
from safetensors.torch import load_file  # noqa: E402
for L in range(B0, B1 + 1):
    x, y = (load_file(str(d / f"recon/block_{L:02d}.safetensors")) for d in (a.run, a.out))
    for k in x:
        if not any(t in k for t in ("o_proj", "down_proj", "up_proj")): assert torch.equal(x[k], y[k]), k; continue
        m = x[k] != 0; assert torch.equal(m, y[k] != 0), k; r = torch.where(m, y[k].double() / x[k].double(), 0.); n_ = m.sum(1).clamp_min(1)
        if "up_proj" in k: assert ((r - r.sum(1, keepdim=True) / n_[:, None]).abs()[m] <= 1e-5 * r.abs()[m]).all(), k
        else:                                      # rank one: ratio = row x column
            i = int(n_.argmax()); j = int(m[:, :].sum(0).argmax()); q = r[:, j:j + 1] * r[i:i + 1] / r[i, j]; assert ((r - q).abs()[m & m[i:i + 1] & m[:, j:j + 1]] <= 1e-4 * r.abs()[m & m[i:i + 1] & m[:, j:j + 1]]).all(), k
say("codes unchanged: o and down differ by row and column scales, up by row scales, every other tensor bit-identical")
if not a.no_ppl:
    v = sb.grid(np.array(np.load(CACHE / f"ids_{REV[:12]}_validation.npy", mmap_mode="r")[:20 * T], np.int64), T); r = sb.perplexity(net, v, say, "compressed"); say(f"perplexity {r['ppl']:.6f} on {r['windows']} windows")
