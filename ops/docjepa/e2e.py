#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["torch", "transformers", "pyarrow", "numpy"]
# ///
"""DOCJEPA-E: the encoder trained with the predictor, on the bench of `match.py`.

`match.py` trained a predictor over frozen vectors. Here the encoder learns too. Four trained arms, same
encoder (all-MiniLM-L6-v2), same data, same scoring rule (`shared.attempts` of the branch):
    frozen  the predictor under the JEPA loss, encoder frozen: the bridge to `match.py`
    bi      the encoder alone under a retrieval loss, score cos(q, c_i): the plain fine-tuned bi-encoder
    ctr     encoder and predictor under the retrieval loss, score cos(z, c_i)
    jepa    encoder and predictor under 1 - cos(z, y); y is the evidence through a target encoder that
            follows the encoder by moving average and takes no gradient; score cos(z, target(c_i))
`cos` is the encoder as published, no training.

A text is its first window (254 tokens), where `match.py` averaged every window of a section.
One file a training in <out>/runs: a run that stops is resumed by the same command.

Usage:
    uv run ops/docjepa/e2e.py --branch <dir with build_qasper.py, shared.py, data/> \
        --stored <results/zero-shot.json> --stored <results/qasper-v1.json> --out <dir> [--smoke]
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_embed import EMBEDDER, EMBEDDER_REVISION, WINDOW, build, check  # noqa: E402
from match import Predictor, paired, rows_of, summary  # noqa: E402

ARMS = ("frozen", "bi", "ctr", "jepa")
ENC_LRS = (1e-5, 3e-5)  # the grid, chosen on validation with seed 0
PRED_LR, TAU, EMA = 3e-4, 0.05, 0.99
SEEDS = (0, 1, 2)
MAX_EPOCHS, PATIENCE, BATCH = 10, 3, 8


class Data:
    """The bench as token ids: one window a text."""

    def __init__(self, papers: dict, questions: dict, tok) -> None:
        self.pad = tok.pad_token_id

        def ids(text: str) -> list[int]:
            x = tok(text, add_special_tokens=False, verbose=False)["input_ids"][:WINDOW] or [tok.unk_token_id]
            return [tok.cls_token_id, *x, tok.sep_token_id]

        self.papers = {}
        for pid, p in papers.items():
            n = len(p["texts"])
            self.papers[pid] = {
                "split": p["split"], "n": n,
                "content": [ids(t) for t in p["texts"]], "crumbs": [ids(c) for c in p["crumbs"]],
                "scalars": torch.tensor(
                    [[i / max(1, n - 1), np.log1p(len(t)) / 10.0, d / 4.0]
                     for i, (t, d) in enumerate(zip(p["texts"], p["depth"]))], dtype=torch.float32)}
        self.split = {
            split: [{"i": i, "id": r["question_id"], "paper": r["paper_id"], "q": ids(r["question"]),
                     "ev": [ids(e) for e in r["evidence"]],
                     "targets": {j for j, v in enumerate(r["relevance"]) if v > 0}}
                    for i, r in enumerate(rows)]
            for split, rows in questions.items()}


def encode(model, seqs: list[list[int]], pad: int, device, grad: bool, chunk: int = 64):
    """Mean-pooled, normalised vectors, in the order of `seqs`."""
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    parts = []
    with torch.set_grad_enabled(grad):
        for b in range(0, len(order), chunk):
            idx = order[b : b + chunk]
            width = max(len(seqs[i]) for i in idx)
            ids = torch.full((len(idx), width), pad)
            mask = torch.zeros((len(idx), width), dtype=torch.long)
            for r, i in enumerate(idx):
                ids[r, : len(seqs[i])] = torch.tensor(seqs[i])
                mask[r, : len(seqs[i])] = 1
            ids, mask = ids.to(device), mask.to(device)
            hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
            m = mask.unsqueeze(-1).float()
            parts.append(nn.functional.normalize((hidden * m).sum(1) / m.sum(1), dim=-1))
    inv = torch.empty(len(order), dtype=torch.long)
    inv[torch.tensor(order)] = torch.arange(len(order))
    return torch.cat(parts)[inv.to(device)]


def paper_vectors(model, data: Data, pids: list[str], device, grad: bool) -> dict:
    """pid -> (content vectors, breadcrumb vectors)."""
    seqs = [s for pid in pids for s in data.papers[pid]["content"] + data.papers[pid]["crumbs"]]
    v = encode(model, seqs, data.pad, device, grad, 64 if grad else 128)
    out, k = {}, 0
    for pid in pids:
        n = data.papers[pid]["n"]
        out[pid] = (v[k : k + n], v[k + n : k + 2 * n])
        k += 2 * n
    return out


def assemble(data: Data, items: list[dict], vec: dict, device):
    n = max(data.papers[it["paper"]]["n"] for it in items)
    b, d = len(items), next(iter(vec.values()))[0].shape[1]
    c, t, s = torch.zeros(b, n, d, device=device), torch.zeros(b, n, d, device=device), torch.zeros(b, n, 3, device=device)
    pad = torch.ones(b, n, dtype=torch.bool, device=device)
    pos = torch.zeros(b, n, dtype=torch.bool, device=device)
    for i, it in enumerate(items):
        ci, ti = vec[it["paper"]]
        k = ci.shape[0]
        c[i, :k], t[i, :k], s[i, :k], pad[i, :k] = ci, ti, data.papers[it["paper"]]["scalars"].to(device), False
        pos[i, list(it["targets"])] = True
    return c, t, s, pad, pos


def evidence(model, data: Data, items: list[dict], device):
    """One vector a question: the mean of its evidence paragraphs' vectors, normalised."""
    v = encode(model, [e for it in items for e in it["ev"]], data.pad, device, False, 128)
    out, k = [], 0
    for it in items:
        out.append(v[k : k + len(it["ev"])].mean(0))
        k += len(it["ev"])
    return nn.functional.normalize(torch.stack(out), dim=-1)


def score(enc, tgt, pred, data: Data, items: list[dict], device) -> tuple[list[list[float]], float, float]:
    """Scores a question, the mean cosine between candidate vectors (1 = collapsed), ms a question."""
    for m in (enc, tgt, pred):
        if m is not None:
            m.eval()
    pids = sorted({it["paper"] for it in items})
    with torch.no_grad():
        ctx = paper_vectors(enc, data, pids, device, False)
        cand = paper_vectors(tgt, data, pids, device, False) if tgt is not None else ctx
        sample = torch.cat([cand[p][0] for p in pids])[:512]
        k = sample.shape[0]
        spread = float(((sample @ sample.T).sum() - k) / (k * (k - 1)))
        out, times = [], []
        for j, it in enumerate(items):  # one question at a time, as the product would
            t0 = time.perf_counter()
            q = encode(enc, [it["q"]], data.pad, device, False)
            if pred is not None:
                c, t, s, pad, _ = assemble(data, [it], ctx, device)
                q = pred(q, c, t, s, pad)[:, 0]
            sc = (cand[it["paper"]][0] @ q[0]).tolist()
            if j < 200:
                times.append(time.perf_counter() - t0)
            out.append(sc)
    return out, spread, 1000 * float(np.median(times))


def train(arm: str, data: Data, attempts, seed: int, enc_lr: float, device, load, smoke: bool) -> dict:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    enc = load().to(device)
    pred = Predictor().to(device) if arm != "bi" else None
    tgt = copy.deepcopy(enc).eval().requires_grad_(False) if arm == "jepa" else None
    groups = [{"params": pred.parameters(), "lr": PRED_LR}] if pred is not None else []
    items = list(data.split["train"])
    val, test = data.split["validation"], data.split["test"]
    fixed = None
    if arm == "frozen":
        enc.eval().requires_grad_(False)
        with torch.no_grad():  # the encoder does not move: its vectors are computed once
            fixed = (paper_vectors(enc, data, sorted({it["paper"] for it in items}), device, False),
                     encode(enc, [it["q"] for it in items], data.pad, device, False, 128),
                     evidence(enc, data, items, device))
    else:
        groups.append({"params": enc.parameters(), "lr": enc_lr})
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    params = [p for g in groups for p in g["params"]]

    best, best_state, stale, history, start = -1.0, None, 0, [], time.time()
    for epoch in range(1 if smoke else MAX_EPOCHS):
        rng.shuffle(items)
        for m in (enc, pred):
            if m is not None and not (m is enc and arm == "frozen"):
                m.train()
        total = 0.0
        for b in range(0, len(items), BATCH):
            chunk = items[b : b + BATCH]
            if fixed is not None:
                vec, q = fixed[0], fixed[1][[it["i"] for it in chunk]]
            else:
                vec = paper_vectors(enc, data, list(dict.fromkeys(it["paper"] for it in chunk)), device, True)
                q = encode(enc, [it["q"] for it in chunk], data.pad, device, True)
            c, t, s, pad, pos = assemble(data, chunk, vec, device)
            z = pred(q, c, t, s, pad)[:, 0] if pred is not None else q
            if arm in ("bi", "ctr"):
                logits = (torch.einsum("bd,bnd->bn", z, c) / TAU).masked_fill(pad, -1e9)
                loss = (torch.logsumexp(logits, 1) - torch.logsumexp(logits.masked_fill(~pos, -1e9), 1)).mean()
            else:
                y = fixed[2][[it["i"] for it in chunk]] if fixed is not None else evidence(tgt, data, chunk, device)
                loss = (1 - (z * y).sum(-1)).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if tgt is not None:
                with torch.no_grad():
                    for pt, pe in zip(tgt.parameters(), enc.parameters()):
                        pt.mul_(EMA).add_(pe, alpha=1 - EMA)
            total += float(loss)
        sc, spread, _ = score(enc, tgt, pred, data, val, device)
        found = summary(rows_of(val, sc, attempts))["found_1"]
        history.append({"epoch": epoch + 1, "loss": total / max(1, len(items) // BATCH), "validation_found_1": found,
                        "candidate_mean_cos": spread, "seconds": round(time.time() - start)})
        print(f"  {arm} lr {enc_lr} seed {seed} {history[-1]}", flush=True)
        if found > best:
            best, stale = found, 0
            best_state = [copy.deepcopy(m.state_dict()) if m is not None else None for m in (enc, tgt, pred)]
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    for m, state in zip((enc, tgt, pred), best_state):
        if m is not None:
            m.load_state_dict(state)
    sc, spread, ms = score(enc, tgt, pred, data, test, device)
    return {"arm": arm, "seed": seed, "enc_lr": enc_lr, "validation_found_1": best, "history": history,
            "seconds": round(time.time() - start), "test_candidate_mean_cos": spread,
            "ms_per_question_median": ms, "test_rows": rows_of(test, sc, attempts)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--branch", type=Path, required=True)
    ap.add_argument("--stored", type=Path, action="append", default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default=None, help="mps, cuda or cpu; default: the first available")
    ap.add_argument("--embedder", type=Path, help="local folder with the embedder's files at the pinned revision")
    ap.add_argument("--smoke", action="store_true", help="48/40/40 questions, one epoch, one seed: does it run")
    args = ap.parse_args()
    from transformers import AutoModel, AutoTokenizer

    device = torch.device(args.device or ("mps" if torch.backends.mps.is_available()
                                          else "cuda" if torch.cuda.is_available() else "cpu"))
    source, kw = (str(args.embedder), {}) if args.embedder else (EMBEDDER, {"revision": EMBEDDER_REVISION})
    tok = AutoTokenizer.from_pretrained(source, **kw)

    def load():
        return AutoModel.from_pretrained(source, **kw)

    papers, questions = build(args.branch)
    check(args.branch, papers, questions)  # control: the branch's questions, passages and relevance
    from shared import attempts, bm25

    if args.smoke:
        questions = {s: rows[: 48 if s == "train" else 40] for s, rows in questions.items()}
    data = Data(papers, questions, tok)
    test = data.split["test"]
    runs = args.out / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    report: dict = {"device": str(device), "torch": torch.__version__, "smoke": args.smoke,
                    "controls": {}, "arms": {}, "paired": {}}
    print(f"device {device}, torch {torch.__version__}", flush=True)

    stored: dict[str, list[dict]] = {}
    for path in args.stored:
        for name, arm in json.loads(path.read_text())["datasets"]["qasper_test"].items():
            if "rows" in arm:
                stored[name] = arm["rows"]
                report["arms"][name] = {"source": f"stored rows, {path.name}", "test": summary(arm["rows"])}
    if "bm25" in stored and not args.smoke:  # control: BM25 recomputed gives the stored rows
        qs = [json.loads(line) for line in (args.branch / "data" / "test.questions.jsonl").open()]
        mine = rows_of(test, [bm25(q["question"], q["passages"]) for q in qs], attempts)
        same = all(abs(a["attempts"] - b["attempts"]) < 1e-9 for a, b in zip(mine, stored["bm25"]))
        report["controls"]["bm25_rows_identical_to_stored"] = same
        assert same, "BM25 does not reproduce the stored rows: the bench is not the branch's"

    enc = load().to(device)
    sc, spread, ms = score(enc, None, None, data, test, device)
    rows = {"cos": [rows_of(test, sc, attempts)]}
    report["arms"]["cos"] = {"source": "no training", "test": summary(rows["cos"][0]),
                             "test_candidate_mean_cos": spread, "ms_per_question_median": ms}
    print(f"cos: {report['arms']['cos']['test']}", flush=True)
    del enc

    def run(arm: str, seed: int, lr: float) -> dict:
        path = runs / f"{arm}-lr{lr}-s{seed}.json"
        if path.exists():
            return json.loads(path.read_text())
        out = train(arm, data, attempts, seed, lr, device, load, args.smoke)
        path.write_text(json.dumps(out))
        return out

    for arm in ARMS:
        grid = ENC_LRS[:1] if arm == "frozen" or args.smoke else ENC_LRS
        tried = {lr: run(arm, 0, lr) for lr in grid}
        lr = max(tried, key=lambda k: tried[k]["validation_found_1"])
        done = [tried[lr]] + [run(arm, seed, lr) for seed in (() if args.smoke else SEEDS[1:])]
        rows[arm] = [r["test_rows"] for r in done]
        first = sorted(summary(r)["found_1"] for r in rows[arm])
        report["arms"][arm] = {
            "source": "trained here", "enc_lr": None if arm == "frozen" else lr,
            "validation_found_1_by_lr_seed0": {str(k): v["validation_found_1"] for k, v in tried.items()},
            "test_per_seed": [summary(r) for r in rows[arm]],
            "test_found_1_median_min_max": [first[len(first) // 2], first[0], first[-1]],
            "test_candidate_mean_cos_per_seed": [r["test_candidate_mean_cos"] for r in done],
            "ms_per_question_median_per_seed": [r["ms_per_question_median"] for r in done],
            "epochs_per_seed": [len(r["history"]) for r in done], "seconds_per_seed": [r["seconds"] for r in done]}
        print(f"{arm}: lr {lr}, test first try {[round(100 * x, 1) for x in first]}", flush=True)

    refs = {**stored, **{k: v[0] for k, v in rows.items()}}
    pairs = [("jepa", name) for name in stored] + [("jepa", b) for b in ("cos", "frozen", "bi", "ctr")] + [("ctr", "bi")]
    for a, b in pairs:
        entry = paired(rows[a][0], refs[b])
        entry["diff_per_seed"] = [paired(r, rows[b][i] if b in rows and i < len(rows[b]) else refs[b])["diff"]
                                  for i, r in enumerate(rows[a])]
        report["paired"][f"{a} - {b}"] = entry
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
