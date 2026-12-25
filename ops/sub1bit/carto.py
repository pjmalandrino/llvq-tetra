#!/usr/bin/env python3
"""Container map of a model: which container suits each group of matrices, block by block, at equal bits. Exploratory.

    carto.py --model Qwen/Qwen3-0.6B-Base --revision <sha> --device mps|cuda       the map, resumable
    carto.py --model ... --revision <sha> --report [--join predictor.csv ...]      only rewrites map.md from map.csv

One group of one block is replaced in the ORIGINAL model (no training), and KL(original || spliced) is read on the
logits through the original tail. Budget of a group: the exact bits of the recipe's products, `lr:<bpw>:mq:tetrak10:44`
on each of its matrices (codes with padding, f16 row scales, the constants of each coder call, indices).

  mlp    product   rank r on gate, up, down
         mixed     the multiple of 24 under r / 4, and the whole neurons the rest of the bits buys
         neurons   whole neurons only, 48-bit word
  attn   product   rank set matrix by matrix on q, k, v, o
         heads     whole heads only, 48-bit word: the set of query heads of largest output energy that fits, a key-value
                   head being paid once when at least one query head it serves is kept. Exact search, not a greedy one.

Neurons and heads are ranked by output energy, |d_i|^2 C_ii for a neuron, mean |O_h z_h|^2 for a head, every token
divided by the energy of the stream it is added to, positions 1 onward. `down` and `o` are solved in closed form on the
inputs the coded matrices before them give (target: the original output of the group), then coded. q, k, v are coded
under the derived metric of metric.py, the same one for both attention containers.

Each candidate has a float twin: the same code path with an identity in place of the coder, so KL(float) is what the
container loses and KL(coded) - KL(float) what the code adds. The twin's row carries the bits of the coded one.

Data: WikiText-2 train cut in windows and permuted as sandbox.py does. The first --calib give every second moment and
every solve, the last --kl-windows only the KL. The test split is never opened. --kl-split validation exists for the
reproduction of ideas/neurons/t2*.txt only, and goes to a directory of its own, as do the gate switches.

map.csv: one row a (block, group, candidate, coded or float), appended when the group is read; a restart skips finished
rows. E is the squared error of the group's output on the KL windows over the output's energy, tokens weighted as above.
kl_windows holds the KL of every window, so that margins are paired. Bits of an index: ceil(log2(number of units)).
Any CSV with columns `block,group` and others joins at report time: its columns are added to map.md and joined.csv, with
the rank correlation of each numeric one against the log ratio of the two pure containers.
"""
import argparse
import csv
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

RUNS = Path.home() / "llvq-sub1bit-runs"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True, help="commit sha, already in the local cache")
    p.add_argument("--out", type=Path, default=RUNS / "carto")
    p.add_argument("--cache", type=Path, default=RUNS / "cache", help="token ids")
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--blocks", help="for example 0-3,20; default all")
    p.add_argument("--groups", default="mlp,attn")
    p.add_argument("--candidates", default="product,mixed,neurons,heads", help="a subset; the others can come later")
    p.add_argument("--bpw", type=float, default=1.0)
    p.add_argument("--calib", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--kl-windows", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", help="directory name; default from the model and the revision")
    p.add_argument("--report", action="store_true")
    p.add_argument("--join", action="append", default=[], type=Path)
    g = p.add_argument_group("reproduction gate")
    g.add_argument("--kl-split", choices=("train", "validation"), default="train")
    g.add_argument("--select", choices=("energy", "random"), default="energy", help="random breaks the choice on purpose")
    g.add_argument("--mlp-rank", type=int, help="rank of the mixed point")
    g.add_argument("--keep", type=int, help="neurons kept at rank 0, whatever the budget")
    g.add_argument("--no-float", action="store_true")
    g.add_argument("--restore-first", action="store_true",
                   help="diagnostic: after the spliced block, the first position takes the original block's output")
    a = p.parse_args(argv)
    a.groups = a.groups.split(",")
    if set(a.groups) - {"mlp", "attn"}:
        p.error("--groups takes mlp, attn")
    a.candidates = a.candidates.split(",")
    if set(a.candidates) - {"product", "mixed", "neurons", "heads"}:
        p.error("--candidates takes product, mixed, neurons, heads")
    if a.kl_windows < 2:
        p.error("--kl-windows 2 at least: the margins need a spread")
    return a


ARGS = parse_args() if __name__ == "__main__" else None
if ARGS and not ARGS.report:        # before numpy and torch are imported
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[_v] = str(ARGS.threads)
    os.environ["HF_HUB_OFFLINE"] = "1"

FIELDS = ["block", "group", "candidate", "kind", "kl", "kl_se", "E", "bits", "bpw", "rank", "kept", "seconds", "kl_windows"]
PURE = {"mlp": ("product", "neurons"), "attn": ("product", "heads")}


# ---------------------------------------------------------------- report

def read_map(path):
    """Finished rows; a line cut by an interruption is dropped from the file."""
    if not path.exists():
        return []
    with open(path, newline="") as f:
        text = f.read()
    whole = text[: text.rfind("\n") + 1]
    rows = [r for r in csv.DictReader(whole.splitlines()) if None not in r.values() and None not in r]
    if whole != text or len(rows) != whole.count("\n") - 1:
        write_csv(path, FIELDS, rows)
    return rows


def write_csv(path, fields, rows):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fields, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def paired(a, b):
    """Mean of KL(a) - KL(b) over the windows, and its standard error."""
    d = [float(x) - float(y) for x, y in zip(a["kl_windows"].split(), b["kl_windows"].split(), strict=True)]
    m = sum(d) / len(d)
    return m, math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d))


def spearman(x, y):
    def rank(v):
        o, r = sorted(range(len(v)), key=v.__getitem__), [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for k in o[i:j + 1]:
                r[k] = (i + j) / 2
            i = j + 1
        return r
    x, y = rank(x), rank(y)
    n, mx, my = len(x), sum(x) / len(x), sum(y) / len(y)
    sx, sy = sum((v - mx) ** 2 for v in x), sum((v - my) ** 2 for v in y)
    return sum((x[i] - mx) * (y[i] - my) for i in range(n)) / math.sqrt(sx * sy) if sx * sy else float("nan")


def report(out, joins=()):
    rows, conf = read_map(out / "map.csv"), json.loads((out / "run.json").read_text())
    if not rows:
        return
    extra, cols = {}, []
    for path in joins:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                key = (int(r.pop("block")), r.pop("group"))
                clash = set(r) & set(FIELDS)
                if clash:
                    raise SystemExit(f"{path}: columns {sorted(clash)} are the map's own")
                extra.setdefault(key, {}).update(r)
                cols += [c for c in r if c not in cols]
    if cols:
        write_csv(out / "joined.csv", FIELDS + cols, [r | extra.get((int(r["block"]), r["group"]), {}) for r in rows])
    by = {}
    for r in rows:
        by.setdefault((int(r["block"]), r["group"]), {})[r["candidate"], r["kind"]] = r
    md = [f"# Container map of {conf['model']}", "",
          f"Revision {conf['revision']}. Untrained splices, one group at a time, {conf['bpw']} b/w asked. KL on "
          f"{conf['kl_windows']} windows of {conf['seq_len']} tokens of the {conf['kl_split']} split, {conf['calib']} other "
          "windows for the second moments. All KL measured, bits exact by the coder's own accounts."
          + (" Diagnostic: the first position leaves the spliced block with the original's output."
             if conf.get("restore_first") else ""), "",
          "The margin compares the best coded candidate with the second one: percent of the second's KL, then the paired "
          "difference over its standard error across windows (se). The coder's seed is not in that error. In each cell: KL "
          "coded (KL float), b/w.", ""]
    points = {c: [] for c in cols}
    for g in ("mlp", "attn"):
        keys = sorted(k for k in by if k[1] == g)
        if not keys:
            continue
        names = list(dict.fromkeys(c for k in keys for c, _ in by[k]))
        md += [f"## {g}", "", "| block | " + " | ".join(names) + " | winner | margin | se | float winner |"
               + "".join(f" {c} |" for c in cols), "|" + "---|" * (len(names) + 5 + len(cols))]
        wins, fwins, sums, real = {}, {}, {}, 0
        for k in keys:
            d = by[k]
            order = sorted((c for c in names if (c, "coded") in d), key=lambda c: float(d[c, "coded"]["kl"]))
            cells = []
            for c in names:
                r, f = d.get((c, "coded")), d.get((c, "float"))
                cells.append(f"{float(r['kl']):.4f} ({float(f['kl']):.4f}), {float(r['bpw']):.3f}" if r and f else
                             f"{float(r['kl']):.4f}, {float(r['bpw']):.3f}" if r else "")
            line, win = "", order[0] if order else ""
            if len(order) > 1:
                a, b = d[win, "coded"], d[order[1], "coded"]
                m, se = paired(b, a)
                line = f"{m / float(b['kl']):.1%} over {order[1]} | {m / se if se else math.inf:.1f}"
                real += m > 2 * se
            else:
                line = " | "
            fl = sorted((c for c in names if (c, "float") in d), key=lambda c: float(d[c, "float"]["kl"]))
            wins[win] = wins.get(win, 0) + 1
            if fl:
                fwins[fl[0]] = fwins.get(fl[0], 0) + 1
            if all((c, "coded") in d for c in names):
                for c in names:
                    s = sums.setdefault(c, [0.0, 0.0, 0])
                    s[0] += float(d[c, "coded"]["kl"])
                    s[1] += float(d[c, "float"]["kl"]) if (c, "float") in d else math.nan
                    s[2] += int(d[c, "coded"]["bits"])
                sums.setdefault("best of each block", [0.0, 0.0, 0])
                sums["best of each block"][0] += float(d[win, "coded"]["kl"])
                sums["best of each block"][1] += float(d[win, "float"]["kl"]) if (win, "float") in d else math.nan
                sums["best of each block"][2] += int(d[win, "coded"]["bits"])
            p, q = PURE[g]
            for c in cols:
                try:
                    v = float(extra[k][c])
                    points[c].append((g, v, math.log(float(d[q, "coded"]["kl"]) / float(d[p, "coded"]["kl"]))))
                except (KeyError, ValueError):
                    pass
            md.append(f"| {k[0]} | " + " | ".join(cells) + f" | {win} | {line} | {fl[0] if fl else ''} |"
                      + "".join(f" {extra.get(k, {}).get(c, '')} |" for c in cols))
        count = lambda w: ", ".join(f"{c} {n}" for c, n in sorted(w.items(), key=lambda x: -x[1]))
        md += ["", f"Winners, coded: {count(wins)}. Winners, float: {count(fwins) or 'not run'}. Margins over 2 standard "
               f"errors: {real} of {len(keys)}.", "",
               "| total over complete blocks | sum of KL coded | sum of KL float | bits |", "|---|---|---|---|"]
        md += [f"| {c} | {s[0]:.4f} | {s[1]:.4f} | {s[2]} |" for c, s in sums.items()] + [""]
    if cols:
        md += ["## Joined columns", "", "Rank correlation (Spearman) with log(KL of the pure " + "/".join(PURE["mlp"][1:])
               + " or heads container / KL of the product), so a negative one means: larger value, less for the product.", "",
               "| column | group | points | rho |", "|---|---|---|---|"]
        for c in cols:
            for g in ("mlp", "attn"):
                pts = [(x, y) for h, x, y in points[c] if h == g]
                if len(pts) > 2:
                    md.append(f"| {c} | {g} | {len(pts)} | {spearman(*zip(*pts)):+.2f} |")
        md.append("")
    (out / "map.md").write_text("\n".join(md))


if ARGS and ARGS.report:
    _tag = ARGS.tag or f"{ARGS.model.split('/')[-1]}@{ARGS.revision[:8]}"
    report(ARGS.out / _tag, ARGS.join)
    raise SystemExit(0)

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import neurons as nr  # noqa: E402  (first: it imports factor_duel before numpy)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sb, fd, ml = nr.sb, nr.sb.fd, nr.ml
mt, ch = ml.mt, sb.ch
LOW, KEEP = ("tetrak10", 44), ("tetra", 48)
CONST = {LOW[0]: 16, KEEP[0]: 32}      # f16 constants matquant bills a call: one for a narrow word, two for the served one
B = fd.BLOCK
up24 = nr.up24
index_bits = lambda n: math.ceil(math.log2(n))


# ---------------------------------------------------------------- bits

def product_bits(bpw, n, m):
    """One matrix as the recipe codes it: two coder calls, a row scale a row of each factor, a constant a call."""
    r = sb.budget_rank(bpw, LOW[1] / B, n, m, B)
    return r, (r * up24(m) + n * up24(r)) * LOW[1] + 16 * (n + r) + 2 * CONST[LOW[0]]


def mlp_plan(a, hidden, width):
    """[(name, spec, neurons)], at most the bits of the product."""
    full, idx = sb.budget_rank(a.bpw, LOW[1] / B, hidden, width, B), index_bits(width)
    const = lambda r, k: 3 * (2 * CONST[LOW[0]] * (r > 0) + CONST[KEEP[0]] * (k > 0))
    # neurons.py bills 12 bits an index and leaves the constants out; both are put right here
    tot = lambda r, k: (2 * nr.bits("up", width, hidden, r, k, KEEP[1]) + nr.bits("down", hidden, width, r, k, KEEP[1])
                        + (idx - 12) * k + const(r, k))
    cap = tot(full, 0)
    assert cap == sum(product_bits(a.bpw, *s)[1] for s in ((width, hidden), (width, hidden), (hidden, width)))

    def buys(r):
        k = 0
        while k + B <= width and tot(r, k + B) <= cap:
            k += B
        return k
    mid = a.mlp_rank if a.mlp_rank is not None else max(B, full // 4 // B * B)
    plan = [("product", full, 0), ("mixed", mid, buys(mid)), ("neurons", 0, a.keep or buys(0))]
    return plan, cap, idx, tot


class Heads:
    """Sizes of the attention, the budget, and the best set of query heads under it."""

    def __init__(self, a, cfg, head_dim):
        self.m, self.nh, self.nk, self.hd = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, head_dim
        assert self.nh % self.nk == 0
        self.rep = self.nh // self.nk
        self.shape = {"q": (self.nh * self.hd, self.m), "k": (self.nk * self.hd, self.m), "v": (self.nk * self.hd, self.m),
                      "o": (self.m, self.nh * self.hd)}
        self.cap = sum(product_bits(a.bpw, *s)[1] for s in self.shape.values())

    def bits(self, nq, nkv):
        rows = (nq + 2 * nkv) * self.hd
        return ((rows * up24(self.m) + self.m * up24(nq * self.hd)) * KEEP[1] + 16 * (rows + self.m) + 4 * CONST[KEEP[0]]
                + nq * index_bits(self.nh))

    def choose(self, energy, rng=None):
        """Query heads kept. A key-value group gives its best heads first, so the state is (heads, groups) kept so far."""
        e = np.asarray(energy, dtype=np.float64)
        if rng is not None:
            e = rng.permutation(len(e)) + 1e6             # as many heads as fit, in a random order
        best = {(0, 0): (0.0, ())}
        for g in range(self.nk):
            own = sorted(range(g * self.rep, (g + 1) * self.rep), key=lambda h: -e[h])
            new = dict(best)
            for (q, k), (s, kept) in best.items():
                for j in range(1, self.rep + 1):
                    key, val = (q + j, k + 1), s + sum(e[h] for h in own[:j])
                    if self.bits(*key) <= self.cap and (key not in new or val > new[key][0]):
                        new[key] = (val, kept + tuple(own[:j]))
            best = new
        return sorted(max(best.values(), key=lambda x: x[0])[1])


# ---------------------------------------------------------------- coding

class FloatStage(sb.Stage):
    """The coder replaced by the identity; the sidecar states what the real call would have cost."""

    def matquant(self, arm, pairs):
        w = dict((LOW, KEEP))[arm]
        side = lambda n, m: {"d_out": n, "coded_cols": m, "proxy_rel": 0.0, "bits": {
            "code": n * up24(m) * w, "row_scales_f16": 16 * n, "centroids_f16": CONST[arm], "tail_f16": 0}}
        return {k: (np.array(x, dtype=np.float32), side(*x.shape)) for k, (x, _) in pairs.items()}


class Coder:
    """One group's coder: real or float, one Stage kept a Hessian so that its factorisations are shared."""

    def __init__(self, a, tmp, L):
        self.a, self.tmp, self.L, self.kept = a, tmp, L, {}

    def stage(self, items, H, coded, share=None):
        """`share`: a key under which stages of the same H reuse one context."""
        s = (sb.Stage if coded else FloatStage)({f"L{self.L}.{t}": w for t, w in items.items()}, H,
                                                (self.a.seed, f"L{self.L}", next(iter(items))), self.tmp, self.a.threads, self.a.seed)
        if share is not None:
            s._ctx = self.kept.get(share)
            self.kept[share] = s.ctx
        return s

    def product(self, items, H, coded, share=None):
        s = self.stage(items, H, coded, share)
        got = sb.c_lr_mq(self.a.bpw, *LOW)(s, list(s.items))
        return {n.split(".")[1]: g[0] for n, g in got.items()}, sum(g[1]["total"] for g in got.values())

    def neurons(self, items, H, coded, r, I, share=None):
        """neurons.py's own coder for gate, up and down."""
        s = self.stage(items, H, coded, share)
        width = items["down"].shape[1] if "down" in items else items["up"].shape[0]
        nr.SET["I"], nr.SET["J"] = I, np.setdiff1d(np.arange(width), I)
        got = nr.c_lrn(self.a.bpw, r, *KEEP)(s, list(s.items))
        return {n.split(".")[1]: g[0] for n, g in got.items()}, sum(g[1]["total"] for g in got.values())

    def rows(self, items, H, coded, R):
        """Kept rows coded whole, the others zero; {t: rows} in R."""
        s = self.stage(items, H, coded)
        got = s.matquant(KEEP[0], {n: sb.pad_input(np.asarray(w, dtype=np.float64)[R[n.split(".")[1]]], H) for n, w in s.items.items()})
        out, bits = {}, 0
        for n, (X, side) in got.items():
            t = n.split(".")[1]
            out[t] = np.zeros(items[t].shape)
            out[t][R[t]] = X[:, : items[t].shape[1]]
            bits += sb.mq_bits(side)["total"]
        return out, bits


# ---------------------------------------------------------------- the model

def check_head(model_id, revision, cfg):
    """load_model keeps no output head and every reader here uses the token table as one."""
    keys = []
    for path in ch.shards(model_id, revision):
        with open(path, "rb") as f:
            keys += json.loads(f.read(int.from_bytes(f.read(8), "little")))
    if not cfg.tie_word_embeddings or "lm_head.weight" in keys:
        raise SystemExit(f"{model_id}: the output head is not tied to the token table (tie_word_embeddings "
                         f"{cfg.tie_word_embeddings}, lm_head.weight {'present' if 'lm_head.weight' in keys else 'absent'} in "
                         "the checkpoint). load_model would drop it and every KL would be wrong. Refused.")


class Map:
    def __init__(self, a):
        import transformers
        self.a, self.t0 = a, time.perf_counter()
        gate = [] if a.kl_split == "train" else ["gate"]
        gate += [f"{k}{v}" for k, v in (("select-", a.select), ("rank", a.mlp_rank), ("keep", a.keep)) if v not in ("energy", None)]
        gate += ["first-restored"] if a.restore_first else []
        name = a.tag or f"{a.model.split('/')[-1]}@{a.revision[:8]}"
        self.out = a.out / "-".join([name, *gate])
        self.out.mkdir(parents=True, exist_ok=True)
        cfg = transformers.AutoConfig.from_pretrained(a.model, revision=a.revision)
        check_head(a.model, a.revision, cfg)
        self.tmp = self.out / f"tmp_{os.getpid()}"
        for d in self.out.glob("tmp_*"):        # left by a killed run; a live one owns the directory
            try:
                os.kill(int(d.name[4:]), 0)
            except ProcessLookupError:
                shutil.rmtree(d)
            else:
                raise SystemExit(f"{d}: another carto.py is writing this map")
        sha = sb.pin_matquant(self.tmp)
        conf = {"model": a.model, "revision": a.revision, "bpw": a.bpw, "calib": a.calib, "seq_len": a.seq_len,
                "kl_split": a.kl_split, "kl_windows": a.kl_windows, "seed": a.seed, "select": a.select,
                "mlp_rank": a.mlp_rank, "keep": a.keep, "device": a.device, "matquant_sha256": sha}
        if a.restore_first:                     # absent when off, so the maps written before the option still resume
            conf["restore_first"] = True
        path = self.out / "run.json"
        if path.exists() and (old := json.loads(path.read_text())) != conf:
            raise SystemExit(f"{path} differs on {[k for k in conf if old.get(k) != conf[k]]}: another map lives there, use --tag")
        path.write_text(json.dumps(conf, indent=1) + "\n")
        self.logfile = open(self.out / "map.log", "a")

        T = a.seq_len
        cal = sb.grid(sb.split_ids(a.model, a.revision, "train", a.cache), T)
        order = np.random.default_rng(a.seed).permutation(len(cal))
        self.W = cal[order[: a.calib]]
        if a.kl_split == "train":
            assert a.calib + a.kl_windows <= len(cal)
            self.V = cal[order[-a.kl_windows:]]
        else:
            self.V = sb.grid(sb.split_ids(a.model, a.revision, "validation", a.cache), T)[: a.kl_windows]
        self.model = ch.load_model(a.model, a.revision).to(a.device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.cfg, self.head = cfg, self.model.embed_tokens.weight
        att = self.model.layers[0].self_attn
        self.heads = Heads(a, cfg, att.head_dim)
        for b in self.model.layers:
            for t, path in ch.PATHS.items():
                w = b.get_submodule(path)
                want = self.heads.shape.get(t) or ((cfg.hidden_size, cfg.intermediate_size) if t == "down" else
                                                   (cfg.intermediate_size, cfg.hidden_size))
                if tuple(w.weight.shape) != want or w.bias is not None:
                    raise SystemExit(f"{path}: {tuple(w.weight.shape)}, bias {w.bias is not None}; expected {want} without bias")
        self.pe = self.model.rotary_emb(torch.zeros(1, 1, cfg.hidden_size, device=a.device), torch.arange(T, device=a.device)[None])
        self.say(f"{a.model} loaded, {len(self.model.layers)} blocks, hidden {cfg.hidden_size}, MLP {cfg.intermediate_size}, "
                 f"heads {self.heads.nh}/{self.heads.nk} of {self.heads.hd}; {a.calib} windows for the moments, "
                 f"{a.kl_windows} {a.kl_split} windows for the KL; {sb.memory(a.device)}")

    def say(self, s):
        s = f"[{time.perf_counter() - self.t0:6.0f}] {s}"
        print(s, flush=True)
        self.logfile.write(s + "\n")
        self.logfile.flush()

    def block(self, L, h):
        return self.model.layers[L](h, attention_mask=None, position_embeddings=self.pe)

    def tail(self, L, h):
        for l in range(L + 1, len(self.model.layers)):
            h = self.block(l, h)
        return self.model.norm(h)[0]

    def run(self):
        a, n = self.a, len(self.model.layers)
        todo = list(range(n))
        if a.blocks:
            todo = sorted({i for p in a.blocks.split(",") for i in range(int(p.split("-")[0]), int(p.split("-")[-1]) + 1)})
            if todo[-1] >= n:
                raise SystemExit(f"--blocks: the model has {n}")
        done = {(int(r["block"]), r["group"], r["candidate"], r["kind"]) for r in read_map(self.out / "map.csv")}
        kinds = ["coded"] if a.no_float else ["float", "coded"]
        need = lambda L: {g: [(c, k) for c in (("product", "mixed", "neurons") if g == "mlp" else ("product", "heads"))
                              for k in kinds if c in a.candidates and (L, g, c, k) not in done] for g in a.groups}
        todo = [L for L in todo if any(need(L).values())]
        if not todo:
            self.say("nothing left to do")
            return
        with torch.no_grad():
            S = [self.model.embed_tokens(torch.from_numpy(w).to(a.device)[None]) for w in self.W]
            V = [self.model.embed_tokens(torch.from_numpy(w).to(a.device)[None]) for w in self.V]
            final = [self.tail(-1, h) for h in V]
            for L in range(todo[-1] + 1):
                t0 = time.perf_counter()
                Yv = [self.block(L, h) for h in V]
                Ys = [self.block(L, h) for h in S]
                if L in todo:
                    want = need(L)
                    for g in a.groups:
                        if want[g]:
                            getattr(self, g)(L, S, Ys, V, Yv, final, want[g])
                    self.say(f"block {L} done in {time.perf_counter() - t0:.0f} s; {sb.memory(a.device)}")
                S, V = Ys, Yv
                if sb.backend(a.device):
                    sb.backend(a.device).empty_cache()

    # ---- what the two groups share

    def moments(self, L, Y, W0, new, at, cols=slice(None)):
        """Closed form of the last matrix of a group. (second moment C of its input with the weights `new` in place, the
        minimiser of |target - W z|^2 pulled to W0 by the coder's own damping). Target: the group's original output.
        `cols`: the inputs that exist; the others are absent from the solve."""
        block, last = self.model.layers[L], "down" if at == "mlp" else "o"
        W0 = W0[last][:, cols]
        W = torch.from_numpy(np.ascontiguousarray(W0, dtype=np.float32)).to(self.a.device)
        C = R = 0
        for (x, y, s) in Y:
            z = self.last_input(block, at, x, new)[:, cols] * s
            C, R = C + z.T @ z / len(z), R + (y * s - z @ W.T).T @ z / len(z)
        C = mt.sym(C.cpu().double() / len(Y)).numpy()
        R = R.cpu().double().numpy() / len(Y)
        return C, W0 + fd.spd_solve(C, R.T, fd.DAMP).T

    def last_input(self, block, at, x, weights):
        """The input of `down` or `o` when the group receives x, with `weights` in place of the matrices before it."""
        mods = {t: block.get_submodule(ch.PATHS[t]) for t in weights}
        with Swap(mods, weights):
            if at == "mlp":
                m = block.mlp
                return m.act_fn(m.gate_proj(x)) * m.up_proj(x)
            got = {}
            k = block.self_attn.o_proj.register_forward_pre_hook(lambda _m, z: got.__setitem__("z", z[0]))
            block.self_attn(hidden_states=x[None], attention_mask=None, position_embeddings=self.pe)
            k.remove()
            return got["z"][0]

    def read(self, L, group, V, Yv, final, built):
        """Appends the rows of `built`, {(candidate, kind): (weights, bits, info, seconds)}."""
        block, K, E, finals = self.model.layers[L], {c: [] for c in built}, {c: 0.0 for c in built}, {}
        t0, power, sub = time.perf_counter(), 0.0, block.mlp if group == "mlp" else block.self_attn
        for i, (h, y, t) in enumerate(zip(V, Yv, final)):
            got = {}
            hook = sub.register_forward_hook(lambda _m, _a, o: got.__setitem__("y", o if group == "mlp" else o[0]))
            self.block(L, h)
            y0 = got["y"]
            s = y.square().sum(-1).rsqrt() if group == "mlp" else (h + y0).square().sum(-1).rsqrt()
            power += float((y0.square().sum(-1) * s * s).mean())
            for c, (w, *_) in built.items():
                with Swap({t_: block.get_submodule(ch.PATHS[t_]) for t_ in w}, w):
                    e = self.block(L, h)
                if self.a.restore_first:
                    e = e.clone()
                    e[:, 0] = y[:, 0]
                E[c] += float(((got["y"] - y0).square().sum(-1) * s * s).mean())
                finals[c] = self.tail(L, e)
            hook.remove()
            tot = {c: 0.0 for c in built}
            for p in range(0, len(t) - 1, 256):
                q = slice(p, min(p + 256, len(t) - 1))
                lt = F.log_softmax(t[q] @ self.head.T, -1)
                pt = lt.exp()
                for c in built:
                    tot[c] = tot[c] + (pt * (lt - F.log_softmax(finals[c][q] @ self.head.T, -1))).sum()
            for c in built:
                K[c].append(float(tot[c]) / (len(t) - 1))
        share = (time.perf_counter() - t0) / len(built)
        size = sum(block.get_submodule(ch.PATHS[t]).weight.numel() for t in (("gate", "up", "down") if group == "mlp" else "qkvo"))
        path = self.out / "map.csv"
        new = not path.exists()
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, FIELDS, lineterminator="\n")
            if new:
                w.writeheader()
            for (c, kind), (_, bits, info, sec) in built.items():
                k = np.array(K[c, kind])
                w.writerow(dict(block=L, group=group, candidate=c, kind=kind, kl=f"{k.mean():.6g}",
                                kl_se=f"{k.std(ddof=1) / len(k) ** .5:.3g}", E=f"{E[c, kind] / power:.6g}", bits=bits,
                                bpw=f"{bits / size:.5f}", seconds=f"{sec + share:.1f}", kl_windows=" ".join(f"{x:.6g}" for x in k), **info))
                self.say(f"block {L} {group:4s} {c:8s}{kind:6s} KL {k.mean():.4f} +- {k.std(ddof=1) / len(k) ** .5:.4f}  E "
                         f"{E[c, kind] / power:.4f}  {bits / size:.4f} b/w  rank {info['rank']} kept {info['kept']}  {sec:.1f} + {share:.1f} s")

    # ---- the MLP

    def mlp(self, L, S, Ys, V, Yv, final, want):
        a, block, t0 = self.a, self.model.layers[L], time.perf_counter()
        W0 = {t: block.get_submodule(ch.PATHS[t]).weight.cpu().double().numpy() for t in ("gate", "up", "down")}
        Y, H, e = [], 0, 0
        for h, y in zip(S, Ys):
            mid = h + block.self_attn(hidden_states=block.input_layernorm(h), attention_mask=None, position_embeddings=self.pe)[0]
            x = block.post_attention_layernorm(mid)[0]
            s = y[0].square().sum(-1, keepdim=True).rsqrt()
            H = H + x.T @ x / len(x)
            e = e + (self.last_input(block, "mlp", x, {}) * s)[1:].square().mean(0)
            Y.append((x, y[0] - mid[0], s))
        H = mt.sym(H.cpu().double() / len(S)).numpy()
        e = e.cpu().double().numpy() * np.square(W0["down"]).sum(0)
        order = np.argsort(-e, kind="stable") if a.select == "energy" else np.random.default_rng(1).permutation(len(e))
        plan, cap, idx, tot = mlp_plan(a, *W0["down"].shape)
        self.say(f"block {L} mlp: moments in {time.perf_counter() - t0:.1f} s; " + ", ".join(
            f"{n} r{r} + {k} of {len(e)}" for n, r, k in plan) + f"; cap {cap} bits; the top half of the neurons has "
            f"{np.sort(e)[::-1][: len(e) // 2].sum() / e.sum():.3f} of the energy")
        cod, built, gu = Coder(a, self.tmp, L), {}, {t: W0[t] for t in ("gate", "up")}
        for name, r, k in plan:
            for kind in ("float", "coded"):
                if (name, kind) not in want:
                    continue
                t0, coded, I = time.perf_counter(), kind == "coded", np.sort(order[:k])
                one = ((lambda it, G, sh=None: cod.product(it, G, coded, sh)) if not k else
                       (lambda it, G, sh=None: cod.neurons(it, G, coded, r, I, sh)))
                new, b1 = one(gu, H, "in")
                C, D = self.moments(L, Y, W0, new, "mlp")
                down, b2 = one({"down": D}, C)
                bits = b1 + b2 + (idx - 12) * k
                assert bits == tot(r, k) and (bits <= cap or a.keep), (name, bits, tot(r, k), cap)
                built[name, kind] = (new | down, bits, {"rank": r, "kept": k}, time.perf_counter() - t0)
        self.read(L, "mlp", V, Yv, final, built)

    # ---- the attention

    def attn(self, L, S, Ys, V, Yv, final, want):
        a, block, hs, t0 = self.a, self.model.layers[L], self.heads, time.perf_counter()
        W0 = {t: block.get_submodule(ch.PATHS[t]).weight.cpu().double().numpy() for t in "qkvo"}
        # metric.py's derived metric, on the original stream: input metric of each of q, k, v, row weights of q and k, gauge of v
        box = type("Box", (), dict(seed=a.seed, L=L, device=torch.device(a.device), pe=self.pe,
                                   student=torch.cat(S), teacher_out=torch.cat(Ys)))
        A, d, G, _ = mt.MetricBox.metrics(box, block)
        del box
        ev, U = torch.linalg.eigh(G)
        assert ev.min() > 0
        M, Mi = (U * ev.sqrt()[:, None]) @ U.mT, (U / ev.sqrt()[:, None]) @ U.mT
        w = {t: np.sqrt(d[t] / d[t].mean())[:, None] for t in "qk"}
        coded_v = torch.einsum("gij,gjb->gib", M, torch.from_numpy(W0["v"]).view(hs.nk, hs.hd, -1)).reshape(hs.shape["v"]).numpy()
        W1 = W0 | {"o": torch.einsum("aghi,gij->aghj", torch.from_numpy(W0["o"]).view(-1, hs.nk, hs.rep, hs.hd), Mi)
                   .reshape(hs.shape["o"]).numpy()}
        items = {"q": w["q"] * W0["q"], "k": w["k"] * W0["k"], "v": coded_v}
        Y, e = [], 0
        for h in S:
            x = block.input_layernorm(h)[0]
            y = block.self_attn(hidden_states=x[None], attention_mask=None, position_embeddings=self.pe)[0][0]
            s = (h[0] + y).square().sum(-1, keepdim=True).rsqrt()
            z = (self.last_input(block, "attn", x, {}) * s)[1:].view(-1, hs.nh, hs.hd)
            O = block.self_attn.o_proj.weight.view(-1, hs.nh, hs.hd)
            e = e + torch.stack([(z[:, i] @ O[:, i].T).square().sum(-1).mean() for i in range(hs.nh)])
            Y.append((x, y, s))
        e = e.cpu().double().numpy()
        Q = hs.choose(e, None if a.select == "energy" else np.random.default_rng(1))
        KV = sorted({q // hs.rep for q in Q})
        span = lambda ids: np.concatenate([np.arange(i * hs.hd, (i + 1) * hs.hd) for i in ids])
        R = {"q": span(Q), "k": span(KV), "v": span(KV)}
        self.say(f"block {L} attn: moments in {time.perf_counter() - t0:.1f} s; heads {Q} on key-value heads {KV}, "
                 f"{e[Q].sum() / e.sum():.3f} of the energy; cap {hs.cap} bits")
        cod, built = Coder(a, self.tmp, L), {}
        for name in ("product", "heads"):
            for kind in ("float", "coded"):
                if (name, kind) not in want:
                    continue
                t0, coded, new, bits = time.perf_counter(), kind == "coded", {}, 0
                for t in "qkv":
                    got, b = (cod.product({t: items[t]}, A[t], coded, t) if name == "product" else
                              cod.rows({t: items[t]}, A[t], coded, R))
                    new[t], bits = got[t] / w.get(t, 1.0), bits + b
                # a dropped query head of a kept key-value head still attends (uniformly): its columns leave the solve
                C, O = self.moments(L, Y, W1, new, "attn", slice(None) if name == "product" else R["q"])
                if name == "product":
                    got, b = cod.product({"o": O}, C, coded)
                    info = {"rank": "/".join(str(product_bits(a.bpw, *hs.shape[t])[0]) for t in "qkvo"), "kept": 0}
                else:
                    X = np.zeros(hs.shape["o"])
                    s = cod.stage({"o": O}, C, coded)
                    q, side = s.matquant(KEEP[0], {"o": sb.pad_input(O, C)})["o"]
                    X[:, R["q"]] = q[:, : len(R["q"])]
                    got, b = {"o": X}, sb.mq_bits(side)["total"] + len(Q) * index_bits(hs.nh)
                    info = {"rank": 0, "kept": len(Q)}
                    assert bits + b == hs.bits(len(Q), len(KV)), (bits + b, hs.bits(len(Q), len(KV)))
                assert bits + b <= hs.cap, (name, bits + b, hs.cap)
                built[name, kind] = (new | got, bits + b, info, time.perf_counter() - t0)
        self.read(L, "attn", V, Yv, final, built)


class Swap:
    """Weights in place of a few modules' own, for the time of a `with`."""

    def __init__(self, mods, weights):
        self.mods, self.weights = mods, weights

    def __enter__(self):
        self.old = {t: m.weight.data for t, m in self.mods.items()}
        for t, m in self.mods.items():
            w = self.weights[t]
            if not torch.is_tensor(w):      # moved once, then reused
                w = self.weights[t] = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)).to(m.weight.device)
            assert w.shape == m.weight.shape
            m.weight.data = w

    def __exit__(self, *_):
        for t, m in self.mods.items():
            m.weight.data = self.old[t]


def main(a):
    torch.set_num_threads(a.threads)
    m = Map(a)
    try:
        m.run()
    finally:
        shutil.rmtree(m.tmp, ignore_errors=True)
        report(m.out, a.join)


if __name__ == "__main__":
    main(ARGS)
