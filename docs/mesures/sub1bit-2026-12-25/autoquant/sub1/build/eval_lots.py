"""Reads coded models on the four sealed lots of PREREG-SUB1 (F, V20, C4, ARC), float32, Qwen3-0.6B-Base.
usage: eval_lots.py [--out DIR] [--v20-only] NAME=RUN_DIR[@LOG] ...
RUN_DIR is the --out of recipe_alloc.py --save-recon (it holds recon/ and sink/); LOG defaults to RUN_DIR.log. GPU lock held by the caller.
Per model, in this order: V20, gate against the last "perplexity .. on 20 windows" line of LOG (1e-3 relative; a failure stops), F, C4, ARC.
Writes OUT/NAME.npz (per window: <lot>_kl, _top1, _ce, _ce0 of the original; arc_logp, arc_logp0, arc_kl, arc_correct) and OUT/NAME.json."""
import os, sys, argparse, glob, hashlib, json, re, time
from pathlib import Path
os.environ["HF_HUB_OFFLINE"] = "1"; sys.dont_write_bytecode = True
def closed(event, args):
    """The WikiText-2 test split cannot be opened by this process, whoever asks."""
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        p = os.fsdecode(args[0]).lower(); f = os.path.basename(p)
        if (f.startswith("ids_") and "test" in f) or ("wikitext" in p and "test" in f): raise PermissionError(f"closed split: {p}")
sys.addaudithook(closed)
SUB1 = Path.home() / "llvq-sub1bit-runs/autoquant/sub1"; HERE = SUB1 / "build"
SB = Path("/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit"); sys.path.insert(0, str(SB))
import sandbox as sb, sink  # noqa: E402  (before numpy)
import numpy as np, torch, torch.nn.functional as F  # noqa: E402
torch.set_num_threads(4)
MODEL, REV, N, H = "Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd", 2048, Path.home() / ".cache/huggingface/hub"
t0 = time.time(); say = lambda *a: print(f"[{time.time()-t0:6.1f}]", *a, flush=True)
sha = lambda a: hashlib.sha256(np.ascontiguousarray(a, np.int64).tobytes()).hexdigest()
# ---------------------------------------------------------------- lots
def validation(a, b):
    """Chunks a to b-1 of 2,048 validation tokens. Nothing at or after chunk 64 is ever sliced."""
    assert 0 <= a < b <= 64, f"validation chunks {a} to {b - 1}: 64 and after are closed"
    v = np.load(HERE / f"cache/ids_{REV[:12]}_validation.npy", mmap_mode="r"); assert N * b <= N * 64
    return np.array(v[N * a:N * b], np.int64).reshape(b - a, N)
def lots():
    L = {"V20": validation(0, 20), "F": validation(20, 64), "C4": np.load(SUB1 / "design/c4_lot.npy")}; want = json.loads((SUB1 / "design/lots.json").read_text())
    for k, n in (("V20", 20), ("F", 44), ("C4", 44)): assert L[k].shape == (n, N) and sha(L[k]) == want[k], f"{k} is not the sealed lot"
    return L
def arc_prompts(n=300):                                  # autoquant/bench.py:99, unchanged but for the names
    from tokenizers import Tokenizer; import pyarrow.parquet as pq
    tok = Tokenizer.from_file(str(H / f"models--Qwen--Qwen3-0.6B-Base/snapshots/{REV}/tokenizer.json")); L = [tok.encode(" " + c).ids for c in "ABCD"]; assert all(len(a) == 1 for a in L)
    rows = [r for r in pq.read_table(glob.glob(str(H / "datasets--allenai--ai2_arc/snapshots/*/ARC-Challenge/test-*.parquet"))[0]).to_pylist() if r["choices"]["label"] == ["A", "B", "C", "D"]]
    p = np.random.default_rng(20261229).permutation(len(rows))[:n]; assert len(p) == n
    return [a[0] for a in L], [(tok.encode("Question: " + rows[i]["question"] + "\n" + "\n".join(f"{c}. {s}" for c, s in zip("ABCD", rows[i]["choices"]["text"])) + "\nAnswer:").ids, "ABCD".index(rows[i]["answerKey"])) for i in p]
# ---------------------------------------------------------------- models and readings
def base(): m = sb.ch.load_model(MODEL, REV).to(DEV); assert next(m.parameters()).dtype == torch.float32; return m.eval()
def coded(d):
    m = base(); sink.load_sink(m, d / "sink"); n = sb.load_recon(m, d / "recon"); assert n == 358, f"{d}: {n} tensors loaded, 358 expected"      # 28 x 11, and 2 x 25 factors of the stored k and v
    assert torch.equal(m.embed_tokens.weight, REF.embed_tokens.weight); return m
@torch.no_grad()
def state(m, x): return m(input_ids=torch.from_numpy(x)[None].to(DEV), use_cache=False).last_hidden_state[0, :-1]
@torch.no_grad()
def text(m, lot):
    """windows x 4: means over positions 0..2046 of KL(original || model), top-1 agreement, cross-entropy, cross-entropy of the original"""
    E, R = REF.embed_tokens.weight, []
    for i, x in enumerate(LOT[lot]):
        if (lot, i) not in H0: H0[lot, i] = state(REF, x)
        h0, h, y, s = H0[lot, i], H0[lot, i] if m is REF else state(m, x), torch.from_numpy(x[1:]).to(DEV), np.zeros(4)
        for a in range(0, len(h), 256):
            c = slice(a, a + 256); lp, lq = (h0[c] @ E.T).log_softmax(-1), (h[c] @ E.T).log_softmax(-1)
            s += torch.stack([(lp.exp() * (lp - lq)).sum(-1), (lp.argmax(-1) == lq.argmax(-1)).float(), F.nll_loss(lq, y[c], reduction="none"), F.nll_loss(lp, y[c], reduction="none")]).cpu().double().sum(1).numpy()
        assert len(h) == N - 1 and np.isfinite(s).all(); R.append(s / len(h))
    return np.array(R)
@torch.no_grad()
def arc(m, bs=32):
    """log-softmax over the four letters after "Answer:"; right padding, which a causal model does not see"""
    LET, P = ARC; E, od, R = REF.embed_tokens.weight, np.argsort([len(p[0]) for p in ARC[1]], kind="stable"), np.zeros((len(P), 4))
    for i in range(0, len(P), bs):
        b = od[i:i + bs]; n = [len(P[j][0]) for j in b]; X = torch.zeros(len(b), max(n), dtype=torch.long)
        for r, j in enumerate(b): X[r, :n[r]] = torch.tensor(P[j][0])
        h = m(input_ids=X.to(DEV), use_cache=False).last_hidden_state; R[b] = (h[torch.arange(len(b)), torch.tensor(n) - 1] @ E[LET].T).log_softmax(-1).cpu().double().numpy()
    return R
def gate(k, got, want, tol):
    ok = abs(got - want) <= tol; say("GATE", "PASS" if ok else "FAIL", k, "observed", got, "wanted", want, "tolerance", tol); GATES[k] = dict(observed=got, wanted=want, tolerance=tol, ok=bool(ok))
    (OUT / "gates.json").write_text(json.dumps(GATES, indent=1)); assert ok, f"{k} failed"
def summary(R): u = R.mean(0); return dict(windows=len(R), kl=u[0], top1=u[1], ce=u[2], ppl=float(np.exp(u[2])), ce_original=u[3], ppl_original=float(np.exp(u[3])))
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--out", type=Path, default=HERE / "eval"); p.add_argument("--device", default="mps"); p.add_argument("--v20-only", action="store_true"); p.add_argument("models", nargs="+")
    A = p.parse_args(); DEV, OUT, GATES, H0 = A.device, A.out, {}, {}; OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "gates.json").exists(): GATES = json.loads((OUT / "gates.json").read_text())
    LOT, ARC, REF = lots(), arc_prompts(), base(); say("lots checked by sha256:", {k: v.shape for k, v in LOT.items()}, "ARC", len(ARC[1]))
    gate("original, V20 perplexity", summary(text(REF, "V20"))["ppl"], 11.8176, 1e-3)
    ANS = np.array([a for _, a in ARC[1]]); z0 = arc(REF); pilot = np.load(SUB1.parent / "d/run0/pilot_arc.npz"); assert (pilot["ans"] == ANS).all()
    gate("original, ARC letters, largest gap to the pilot's log-probabilities", float(abs(z0 - pilot["z0"]).max()), 0.0, 1e-2)
    for spec in A.models:
        name, rest = spec.split("=", 1); d, _, log = rest.partition("@"); d = Path(d).expanduser(); log = Path(log).expanduser() if log else Path(f"{d}.log")
        m, D, J = coded(d), {}, dict(name=name, run=str(d), label="measured", dtype="float32", arc=None)
        lines = re.findall(r"\] perplexity ([\d.]+) on 20 windows", log.read_text(errors="replace")); assert lines, f"{log}: no perplexity line"
        for lot in ("V20",) if A.v20_only else ("V20", "F", "C4"):
            R = text(m, lot); D |= {f"{lot}_{k}": R[:, i] for i, k in enumerate(("kl", "top1", "ce", "ce0"))}; J[lot] = dict(summary(R), sha256=sha(LOT[lot])); say(name, lot, json.dumps(J[lot]))
            if lot == "V20": w = float(lines[-1]); gate(f"{name}, V20 perplexity against {log.name}", J[lot]["ppl"], w, 1e-3 * w)
        if not A.v20_only:
            z = arc(m); k = (np.exp(z0) * (z0 - z)).sum(-1); D |= dict(arc_logp=z, arc_logp0=z0, arc_kl=k, arc_correct=z.argmax(1) == ANS)
            J["arc"] = dict(questions=len(ANS), letter_kl=k.mean(), accuracy=float((z.argmax(1) == ANS).mean()), accuracy_original=float((z0.argmax(1) == ANS).mean()), letter_agreement=float((z.argmax(1) == z0.argmax(1)).mean())); say(name, "ARC", json.dumps(J["arc"]))
        np.savez(OUT / f"{name}.npz", **D); (OUT / f"{name}.json").write_text(json.dumps(J, indent=1)); del m; say(name, "saved")
    say("done, GPU driver memory", round(torch.mps.driver_allocated_memory() / 1e9, 2) if DEV == "mps" else 0, "GB")
