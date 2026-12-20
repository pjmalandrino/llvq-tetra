#!/usr/bin/env python3
"""DOCJEPA-M: a predictor over section vectors against Docling Studio's rankers, on the branch's bench.

Arms trained here, all on the vectors of `build_embed.py`, all scored by `cos(z, c_i)`:
    cos     no training: the question vector against each section vector
    ctr     the predictor under a retrieval loss (cross-entropy over the paper's sections)
    jepa    the predictor under a latent prediction loss (1 - cos to the evidence vector, frozen target)
    jepa+a  jepa, after a stage with no question: predict the vector of a masked section

The scoring rule is the branch's own (`shared.attempts`, found within 1, 3 and 5), and the rankers the
branch measured are read from its stored per-question rows, so every difference is paired by question.

Usage:
    python match.py --vec <dir of build_embed.py> --branch <dir with shared.py> \
        --stored zero-shot.json --stored qasper-v1.json --out report.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

D = 384
LRS = (1e-4, 3e-4, 1e-3)
TAUS = (0.02, 0.05, 0.1)
SEEDS = (0, 1, 2)
MAX_EPOCHS, PATIENCE, BATCH = 60, 8, 32
STAGE_A_EPOCHS, MASK_SHARE = 30, 0.15


class Bench:
    def __init__(self, vec: Path) -> None:
        meta = json.loads((vec / "meta.json").read_text())
        sec = np.load(vec / "sections.npz")
        self.content = torch.from_numpy(sec["content"])
        self.crumbs = torch.from_numpy(sec["crumbs"])
        self.papers = meta["papers"]
        self.scalars = {}
        for pid, p in self.papers.items():
            n = p["n"]
            self.scalars[pid] = torch.tensor(
                [[i / max(1, n - 1), np.log1p(c) / 10.0, d / 4.0] for i, (c, d) in enumerate(zip(p["chars"], p["depth"]))],
                dtype=torch.float32)
        self.split = {}
        for split, rows in meta["questions"].items():
            z = np.load(vec / f"{split}.npz")
            q, y = torch.from_numpy(z["q"]), torch.from_numpy(z["y"])  # read once: indexing the file reloads it
            self.split[split] = [
                {"id": r["id"], "paper": r["paper"], "q": q[i], "y": y[i],
                 "targets": {j for j, v in enumerate(r["relevance"]) if v > 0}}
                for i, r in enumerate(rows)]

    def sections(self, pid: str):
        p = self.papers[pid]
        s = slice(p["offset"], p["offset"] + p["n"])
        return self.content[s], self.crumbs[s], self.scalars[pid]

    def batch(self, items: list[dict]):
        n = max(self.papers[it["paper"]]["n"] for it in items)
        b = len(items)
        c, t, s = torch.zeros(b, n, D), torch.zeros(b, n, D), torch.zeros(b, n, 3)
        pad = torch.ones(b, n, dtype=torch.bool)
        pos = torch.zeros(b, n, dtype=torch.bool)
        for i, it in enumerate(items):
            ci, ti, si = self.sections(it["paper"])
            k = ci.shape[0]
            c[i, :k], t[i, :k], s[i, :k], pad[i, :k] = ci, ti, si, False
            for j in it.get("targets", ()):
                pos[i, j] = True
        return c, t, s, pad, pos


class Predictor(nn.Module):
    """One token for the question (or for "no question"), one per section; the answer is read at token 0."""

    def __init__(self) -> None:
        super().__init__()
        self.q_in = nn.Linear(D, D)
        self.sec_in = nn.Linear(2 * D + 3, D)
        self.doc_tok = nn.Parameter(torch.zeros(D))
        self.mask_vec = nn.Parameter(torch.zeros(D))
        layer = nn.TransformerEncoderLayer(D, 6, 4 * D, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 4, enable_nested_tensor=False)
        self.head = nn.Linear(D, D)

    def forward(self, q, c, t, s, pad, masked=None):
        if masked is not None:
            c = torch.where(masked.unsqueeze(-1), self.mask_vec.expand_as(c), c)
        first = self.q_in(q) if q is not None else self.doc_tok.expand(c.shape[0], D)
        x = torch.cat([first.unsqueeze(1), self.sec_in(torch.cat([t, c, s], -1))], 1)
        key = torch.cat([torch.zeros(pad.shape[0], 1, dtype=torch.bool, device=pad.device), pad], 1)
        return nn.functional.normalize(self.head(self.enc(x, src_key_padding_mask=key)), dim=-1)


def scores_of(model, bench, items) -> list[list[float]]:
    out = []
    model.eval()
    with torch.no_grad():
        for b in range(0, len(items), 128):
            chunk = items[b : b + 128]
            c, t, s, pad, _ = bench.batch(chunk)
            z = model(torch.stack([it["q"] for it in chunk]), c, t, s, pad)[:, 0]
            sc = torch.einsum("bd,bnd->bn", z, c)
            out += [sc[i, : bench.papers[it["paper"]]["n"]].tolist() for i, it in enumerate(chunk)]
    return out


def rows_of(items, scores, attempts) -> list[dict]:
    return [{"id": it["id"], "attempts": attempts(sc, it["targets"])} for it, sc in zip(items, scores)]


def summary(rows) -> dict:
    n = len(rows)
    return {"questions": n, **{f"found_{k}": sum(r["attempts"] <= k for r in rows) / n for k in (1, 3, 5)}}


def stage_a(model, bench, seed: int, lr: float) -> None:
    """No question: hide the content vector of some sections of a train paper and predict it."""
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(seed)
    pids = [pid for pid, p in bench.papers.items() if p["split"] == "train" and p["n"] >= 2]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    for _ in range(STAGE_A_EPOCHS):
        rng.shuffle(pids)
        model.train()
        for b in range(0, len(pids), BATCH):
            c, t, s, pad, _ = bench.batch([{"paper": pid} for pid in pids[b : b + BATCH]])
            masked = (torch.rand(pad.shape, generator=g) < MASK_SHARE) & ~pad
            for i in range(pad.shape[0]):  # at least one hidden section a paper
                if not masked[i].any():
                    masked[i, rng.randrange(int((~pad[i]).sum()))] = True
            pred = model(None, c, t, s, pad, masked)[:, 1:]
            loss = (1 - (pred * c).sum(-1))[masked].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


def train(arm: str, bench, attempts, seed: int, lr: float, tau: float | None, pretrained=None):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = Predictor()
    if pretrained is not None:
        model.load_state_dict(pretrained)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    items = list(bench.split["train"])
    best, best_state, stale = -1.0, None, 0
    for _ in range(MAX_EPOCHS):
        rng.shuffle(items)
        model.train()
        for b in range(0, len(items), BATCH):
            chunk = items[b : b + BATCH]
            c, t, s, pad, pos = bench.batch(chunk)
            z = model(torch.stack([it["q"] for it in chunk]), c, t, s, pad)[:, 0]
            if arm == "ctr":
                logits = (torch.einsum("bd,bnd->bn", z, c) / tau).masked_fill(pad, -1e9)
                loss = (torch.logsumexp(logits, 1) - torch.logsumexp(logits.masked_fill(~pos, -1e9), 1)).mean()
            else:
                loss = (1 - (z * torch.stack([it["y"] for it in chunk])).sum(-1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = bench.split["validation"]
        score = summary(rows_of(val, scores_of(model, bench, val), attempts))["found_1"]
        if score > best:
            best, stale = score, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, best


def paired(a: list[dict], b: list[dict], resamples: int = 2000, seed: int = 0) -> dict:
    """Difference of first-try hit rates, a - b, in points, with a 95 % interval over question resamples."""
    by = {r["id"]: r["attempts"] <= 1 for r in b}
    d = np.array([float(r["attempts"] <= 1) - float(by[r["id"]]) for r in a])
    rng = np.random.default_rng(seed)
    means = np.sort(d[rng.integers(0, len(d), (resamples, len(d)))].mean(1))
    return {"diff": 100 * d.mean(), "lo": 100 * means[int(0.025 * (resamples - 1))],
            "hi": 100 * means[int(0.975 * (resamples - 1))], "discordant": float((d != 0).mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vec", type=Path, required=True)
    ap.add_argument("--branch", type=Path, required=True)
    ap.add_argument("--stored", type=Path, action="append", default=[])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.branch))
    from shared import attempts, bm25, random_found

    torch.set_num_threads(4)
    bench = Bench(args.vec)
    test = bench.split["test"]
    report: dict = {"controls": {}, "arms": {}, "choices": {}, "paired": {}}

    # Control 1: the instrument. The oracle finds everything, its reverse nothing on first try,
    # and a random order sits on the analytic rate.
    n_of = [bench.papers[it["paper"]]["n"] for it in test]
    oracle = [[1.0 if j in it["targets"] else 0.0 for j in range(n)] for it, n in zip(test, n_of)]
    rnd = random.Random(0)
    report["controls"]["oracle_found_1"] = summary(rows_of(test, oracle, attempts))["found_1"]
    report["controls"]["reverse_found_1"] = summary(rows_of(test, [[-x for x in sc] for sc in oracle], attempts))["found_1"]
    report["controls"]["random_found_1_measured"] = summary(
        rows_of(test, [[rnd.random() for _ in range(n)] for n in n_of], attempts))["found_1"]
    report["controls"]["random_found_1_analytic"] = sum(
        random_found(n, len(it["targets"]), 1) for it, n in zip(test, n_of)) / len(test)

    # The rankers the branch measured, from its stored rows.
    stored: dict[str, list[dict]] = {}
    for path in args.stored:
        for name, arm in json.loads(path.read_text())["datasets"]["qasper_test"].items():
            if "rows" in arm:
                stored[name] = arm["rows"]
                assert [r["id"] for r in arm["rows"]] == [it["id"] for it in test], name
                report["arms"][name] = {"source": f"stored rows, {path.name}", "test": summary(arm["rows"])}

    # Control 2: BM25 recomputed on the branch's passages gives the stored rows, question for question.
    if "bm25" in stored:
        questions = [json.loads(line) for line in (args.branch / "data" / "test.questions.jsonl").open()]
        mine = rows_of(test, [bm25(q["question"], q["passages"]) for q in questions], attempts)
        report["controls"]["bm25_rows_identical_to_stored"] = all(
            abs(a["attempts"] - b["attempts"]) < 1e-9 for a, b in zip(mine, stored["bm25"]))

    cos = rows_of(test, [(bench.sections(it["paper"])[0] @ it["q"]).tolist() for it in test], attempts)
    report["arms"]["cos"] = {"source": "no training", "test": summary(cos)}
    arm_rows = {"cos": cos}

    start = time.time()
    for arm in ("ctr", "jepa", "jepa+a"):
        grid = [(lr, tau) for lr in LRS for tau in (TAUS if arm == "ctr" else (None,))]
        states = {}
        if arm == "jepa+a":
            for seed in SEEDS:
                torch.manual_seed(seed)
                m = Predictor()
                stage_a(m, bench, seed, 3e-4)
                states[seed] = {k: v.clone() for k, v in m.state_dict().items()}
        tried = {}
        for lr, tau in grid:  # hyperparameters on validation, seed 0
            tried[(lr, tau)] = train(arm, bench, attempts, 0, lr, tau, states.get(0))
            print(f"{arm} lr {lr} tau {tau}: validation first try {tried[(lr, tau)][1]:.4f}  [{time.time() - start:.0f} s]", flush=True)
        (lr, tau) = max(tried, key=lambda k: tried[k][1])
        report["choices"][arm] = {"lr": lr, "tau": tau, "validation_found_1_seed0": tried[(lr, tau)][1]}
        per_seed = []
        for seed in SEEDS:
            model = tried[(lr, tau)][0] if seed == 0 else train(arm, bench, attempts, seed, lr, tau, states.get(seed))[0]
            rows = rows_of(test, scores_of(model, bench, test), attempts)
            per_seed.append(rows)
            print(f"{arm} seed {seed}: test {summary(rows)}", flush=True)
            if seed == 0 and arm == "jepa":
                torch.save(model.state_dict(), args.out.with_suffix(".jepa-seed0.pt"))
                model.eval()
                it = test[0]
                c, t, s, pad, _ = bench.batch([it])
                times = []
                with torch.no_grad():
                    for _ in range(200):
                        t0 = time.perf_counter()
                        model(it["q"].unsqueeze(0), c, t, s, pad)
                        times.append(time.perf_counter() - t0)
                report["jepa_forward_ms_median_cpu"] = 1000 * float(np.median(times))
        arm_rows[arm] = per_seed[0]
        report["arms"][arm] = {"source": "trained here", "test_per_seed": [summary(r) for r in per_seed],
                               "rows_per_seed": per_seed}

    pairs = [("jepa", name) for name in stored] + [("jepa", "cos"), ("jepa", "ctr"), ("jepa+a", "jepa"), ("ctr", "cos")]
    for a, b in pairs:
        ref = stored.get(b) or arm_rows[b]
        entry = paired(arm_rows[a], ref)
        if a in ("jepa", "jepa+a", "ctr") and report["arms"][a].get("rows_per_seed"):
            other = report["arms"].get(b, {}).get("rows_per_seed")
            entry["diff_per_seed"] = [
                paired(rows, other[i] if other else ref)["diff"] for i, rows in enumerate(report["arms"][a]["rows_per_seed"])]
        report["paired"][f"{a} - {b}"] = entry
    for arm in ("ctr", "jepa", "jepa+a"):
        del report["arms"][arm]["rows_per_seed"]
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("controls", "choices", "paired")}, indent=1))


if __name__ == "__main__":
    main()
