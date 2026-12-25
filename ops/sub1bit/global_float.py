#!/usr/bin/env python3
"""Prepare, then code: the global stage with the left factor A in floats, then A coded once toward it.

EXPLORATORY. `train --arm floatA` stores A in floats and bills nothing for it; `recode` is what makes it a format.

    global_float.py --mode train  --arm scales|floatA --recon <run>/recon --out <dir> [global_tune options]
    global_float.py --mode train  --arm floatA --factors <dump>/factors --recon <run>/recon --out <dir> --save-recon
    global_float.py --mode recode --factors <dump>/factors --prepared <dir> --recon <dir>/recon --out <dir2>

`train`, arm `scales`: global_tune.tune itself (row and column scales, norm weights), further steps from a stored
reconstruction. Arm `floatA`: the same scales and norms, and every coded projection is replaced by
s1 * A (Bt (s2 * x)) with A trainable and Bt frozen, under KL(teacher || student). The two arms share the windows,
their order, the seed and the scale learning rate; A gets, per matrix, the scale learning rate times the rms of its
entries, so that one Adam step moves A by the same relative amount as it moves a scale (whose value is about 1).
  Without --factors, Bt is V_r^T of an SVD of the stored product at the rank of --rank-source: the ceiling run.
  With --factors (written by recode_dump.py, which reruns the source block stage and keeps every coded factor), Bt is
  the CODED right factor of each product times the column scale folded into it, found by fitting the stored matrix
  as diag(d1) (s A_q B_q) diag(d2) (v, whose rows are mixed by the gauge M^-1, takes the d2 of q: one s2 is shared by
  q, k, v at both stages). A starts as the exact least-squares solution, so the model at step 0 is the stored one.
  --save-recon then also writes <out>/float_factors.pt: A with s1 folded, d2 with s2 folded, and the dump file.
  --warmup radam (default) multiplies the learning rate of A, and only A, by the variance rectification term of
  RAdam (Liu et al. 2020): 0 while rho_t <= 4, then r_t, from Adam's own beta2 and nothing else. Scales keep the
  plain cosine schedule, so the scales arm is unchanged by it.

`recode`: A of every product is coded ONCE by matquant, toward the trained A, with the coded B of the dump kept as
it is: the second half of sandbox.c_lr_mq, Gz = Bt Hd Bt^T, then the row refit of c_lr_mq. Blocks in order; the
Hessians come from the student stream of the model being recoded (blocks before L already recoded), on
--hess-windows calibration windows of the source run. o, gate, up, down: H = mean x x^T of their input. q, k, v:
the input metric of metric.py (MetricBox.metrics, one backward pass a window), scaled to the trace of H; for v the
output metric G of the same call: the coder sees M A (M = G^1/2 per value head) and A = M^-1 code(M A), as in the
block stage; o is not touched. The bits of every recoded A are counted by sandbox.mq_bits and must equal the dump's,
field by field: the run refuses otherwise.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path


def parse_args(argv=None):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--mode", choices=("train", "recode"), required=True)
    p.add_argument("--arm", choices=("scales", "floatA"), default="scales")
    p.add_argument("--rank-source", default=os.path.expanduser("~/llvq-sub1bit-runs/B4/result.json"))
    p.add_argument("--factors", help="<dump>/factors of recode_dump.py: the coded factors of the source run")
    p.add_argument("--prepared", help="recode: the train --arm floatA --factors directory (float_factors.pt)")
    p.add_argument("--warmup", choices=("radam", "none"), default="radam", help="train: schedule factor of A only")
    p.add_argument("--hess-windows", type=int, default=16, help="recode: calibration windows of 2,048 for H")
    p.add_argument("--skip-before", action="store_true", help="train: do not read the perplexity before")
    own, rest = p.parse_known_args(argv)
    if own.mode == "recode" and not (own.factors and own.prepared):
        p.error("recode wants --factors and --prepared")
    return own, rest


if __name__ == "__main__":
    OWN, REST = parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import global_tune as gt  # noqa: E402
    ARGS = gt.parse_args(REST)
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[_v] = str(ARGS.threads)
    os.environ["HF_HUB_OFFLINE"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import global_tune as gt  # noqa: E402
import sandbox as sb  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

BETA2 = 0.999          # torch.optim.Adam's default, which the optimiser below uses


class LowRankScaled(torch.nn.Module):
    """y = diag(s1) A Bt diag(s2) x, A trainable, Bt frozen. Same interface as sandbox.ScaledLinear."""

    def __init__(self, A, Bt, s2):
        super().__init__()
        self.A = torch.nn.Parameter(A, requires_grad=False)
        self.Bt, self.s2 = Bt, s2
        self.s1 = torch.ones(A.shape[0], device=A.device, requires_grad=True)

    def forward(self, x):
        return ((x * self.s2) @ self.Bt.T @ self.A.T) * self.s1

    def fold(self):
        return self.s1[:, None] * (self.A @ self.Bt) * self.s2


def split(W, r):
    """W = A Bt at rank r, A = U_r S_r, Bt = V_r^T, through the eigenvectors of the smaller Gram matrix
    (the LAPACK SVD refuses these matrices: they have exactly r nonzero singular values). Also the
    energy share past the rank, which is the reload error."""
    W = W.double()
    if W.shape[1] <= W.shape[0]:
        w, V = torch.linalg.eigh(W.T @ W)
        V = V.flip(1)[:, :r]
        A, Bt = W @ V, V.T
    else:
        w, U = torch.linalg.eigh(W @ W.T)
        U = U.flip(1)[:, :r]
        s = (U.T @ W).norm(dim=1)
        A, Bt = U * s, (U.T @ W) / s[:, None]
    tail = float(((W - A @ Bt).square().sum() / W.square().sum()))
    return A.float().contiguous(), Bt.float().contiguous(), tail


def ranks_of(path):
    return {(r["block"], r["type"]): r["rank"] for r in json.loads(Path(path).read_text())["matrices_detail"]}


def rectifier(t):
    """RAdam's variance rectification at Adam step t >= 1 (Liu et al. 2020, eq. 7); 0 where it is undefined."""
    rho_inf = 2 / (1 - BETA2) - 1
    rho = rho_inf - 2 * t * BETA2 ** t / (1 - BETA2 ** t)
    if rho <= 4:
        return 0.0
    return float(np.sqrt((rho - 4) * (rho - 2) * rho_inf / ((rho_inf - 4) * (rho_inf - 2) * rho)))


# ---------------------------------------------------------------- coded factors of the source run

def dump_files(factors):
    """{(L, t): [paths in coding order]}; `down` has three under --dose."""
    out = {}
    for f in sorted(Path(factors).glob("*.npz")):
        L, t = f.stem.split("_", 1)[1].split(".")
        out.setdefault((int(L[1:]), t), []).append(f)
    return out


def load_dump(f):
    z = np.load(f)
    return {"A": z["A"].astype(np.float64), "B": z["B"].astype(np.float64), "s": z["s"],
            "sideA": json.loads(str(z["sideA"])), "sideB": json.loads(str(z["sideB"])), "bits": json.loads(str(z["bits"]))}


def rank1_ratio(W, P, iters=50):
    """d1, d2 with W ~ diag(d1) P diag(d2), alternating least squares; and the relative residual."""
    d1, d2 = np.ones(W.shape[0]), np.ones(W.shape[1])
    WP, P2 = W * P, P * P
    for _ in range(iters):
        d2 = (WP.T @ d1) / np.maximum(P2.T @ (d1 * d1), 1e-300)
        d1 = (WP @ d2) / np.maximum(P2 @ (d2 * d2), 1e-300)
    res = float(np.linalg.norm(W - d1[:, None] * P * d2) / np.linalg.norm(W))
    return d1, d2, res


def coded_right_factors(model, coded, factors, log):
    """{(L, t): (Bt = B_q diag(d2) f32, d2, dump path, residual of W - A Bt)} for every stored product."""
    files, out = dump_files(factors), {}
    for L in coded:
        block, d2_of = model.layers[L], {}
        for t in ("q", "k", "o", "gate", "up", "down", "v"):
            W = block.get_submodule(sb.ch.PATHS[t]).weight.detach().cpu().double().numpy()
            best = None
            for f in files[L, t]:
                z = load_dump(f)
                if t == "v":                      # rows mixed by the gauge: the column scale of q, shared
                    d2 = d2_of["q"]
                else:
                    _, d2, res = rank1_ratio(W, (z["s"][:, None] * z["A"]) @ z["B"])
                Bt = z["B"] * d2
                A = np.linalg.solve(Bt @ Bt.T, Bt @ W.T).T
                res = float(np.linalg.norm(W - A @ Bt) / np.linalg.norm(W))
                if best is None or res < best[3]:
                    best = (Bt, d2, f, res)
            d2_of[t] = best[1]
            if best[3] > 1e-3:
                raise SystemExit(f"block {L} {t}: no coded factor of {factors} reproduces the stored matrix "
                                 f"(best residual {best[3]:.2e}); the dump is not of this run")
            out[L, t] = best
        rel = d2_of["k"] / d2_of["q"]
        log(f"block {L}: coded factors found, residuals " + " ".join(f"{t} {out[L, t][3]:.1e}" for t in sb.ch.PATHS)
            + f"; column scale of k / q spread {rel.std() / rel.mean():.1e}"
            + (f"; down picked {out[L, 'down'][2].stem}" if len(files[L, "down"]) > 1 else ""))
    return out


# ---------------------------------------------------------------- train

def tune(model, coded, windows, teacher, a, own, log):
    """global_tune.tune with, under arm floatA, the low-rank modules and A in the optimiser."""
    head, fit = model.embed_tokens.weight.detach(), len(windows) - a.holdout
    dev = head.device
    for p in model.parameters():
        p.requires_grad_(False)
    ranks = ranks_of(own.rank_source) if own.arm == "floatA" and not own.factors else None
    right = coded_right_factors(model, coded, own.factors, log) if own.arm == "floatA" and own.factors else None
    layers, scales, norms, groups, tails = {}, [], [], [], []
    for L in coded:
        block = model.layers[L]
        for types in sb.STAGES:
            b = None
            for t in types:
                parent = block.self_attn if t in "qkvo" else block.mlp
                old = getattr(parent, f"{t}_proj")
                b = torch.ones(old.in_features, device=dev) if b is None else b
                if own.arm == "scales":
                    new = sb.ScaledLinear(old.weight.detach(), b)
                else:
                    if right is None:
                        A, Bt, tail = split(old.weight.detach().cpu(), ranks[L, t])
                    else:
                        Bt64, _, _, tail = right[L, t]
                        W = old.weight.detach().cpu().double().numpy()
                        A = torch.from_numpy(np.linalg.solve(Bt64 @ Bt64.T, Bt64 @ W.T).T).float().contiguous()
                        Bt = torch.from_numpy(Bt64).float().contiguous()
                    tails.append(tail)
                    new = LowRankScaled(A.to(dev), Bt.to(dev), b)
                    rms = float(A.square().mean().sqrt())
                    groups.append({"params": [new.A], "lr": a.lr * rms})
                    old.weight = None    # the dense copy is not needed while A trains
                setattr(parent, f"{t}_proj", new)
                layers[L, t] = (parent, old, new)
                scales.append(new.s1)
            scales.append(b)
        norms += [p for n, p in block.named_parameters() if n.endswith("norm.weight")]
    params = scales + norms
    for p in params:
        p.requires_grad_(True)
    for g in groups:
        g["params"][0].requires_grad_(True)
    n_a = sum(g["params"][0].numel() for g in groups)
    log(f"arm {own.arm}: {len(coded)} coded blocks, {sum(p.numel() for p in scales)} scale values, "
        f"{sum(p.numel() for p in norms)} norm values, {n_a} float entries of A"
        + (f", right factor {'coded, from ' + own.factors if right else 'V_r^T of an SVD'}, warmup of A {own.warmup}"
           if own.arm == "floatA" else ""))
    if tails:
        log(f"{'least-squares residual on the coded B' if right else 'SVD at the source ranks: energy past the rank'}"
            f", max {max(tails):.3e}, mean {np.mean(tails):.3e}")

    @torch.no_grad()
    def held():
        return float(np.mean([gt.kl_grad(gt.hidden(model, windows[i]), teacher[i].float(), head, False)[0]
                              for i in range(fit, len(windows))]))

    cosine = lambda t: 0.5 * (1 + np.cos(np.pi * t / max(a.steps, 1)))  # noqa: E731
    lam_a = (lambda t: cosine(t) * rectifier(t + 1)) if own.warmup == "radam" else cosine
    opt = torch.optim.Adam([{"params": params, "lr": a.lr}] + groups)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, [cosine] + [lam_a] * len(groups))
    rng, order, recent = np.random.default_rng([a.seed, 1]), [], []
    curve, spent = [{"step": 0, "held_kl": held(), "train_kl": None}], 0.0
    log(f"step 0: held-out KL {curve[0]['held_kl']:.5f}")
    for step in range(1, a.steps + 1):
        t0 = time.perf_counter()
        if not order:
            order = rng.permutation(fit).tolist()
        i = order.pop()
        ht = teacher[i].float()
        h = gt.hidden(model, windows[i])
        kl, g = gt.kl_grad(h.detach(), ht, head, True)
        h.backward(g)
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if dev.type == "mps":
            torch.mps.synchronize()
        spent += time.perf_counter() - t0
        recent.append(kl)
        if step % a.log_every == 0 or step == a.steps:
            curve.append({"step": step, "held_kl": held(), "train_kl": float(np.mean(recent))})
            log(f"step {step}: train KL {curve[-1]['train_kl']:.5f} (mean of the last {len(recent)} steps), "
                f"held-out KL {curve[-1]['held_kl']:.5f}, {spent / step:.2f} s a step, {sb.memory(dev)}")
            recent = []
    kept = {}
    with torch.no_grad():
        for (L, t), (parent, old, new) in layers.items():
            W = new.fold().detach().contiguous()
            if right is not None:
                Bt64, d2, f, _ = right[L, t]
                kept[L, t] = {"A": (new.s1[:, None] * new.A).cpu().double(),
                              "d2": torch.from_numpy(d2) * new.s2.detach().cpu().double(), "file": f.name}
            old.weight = torch.nn.Parameter(W, requires_grad=False)
            setattr(parent, f"{t}_proj", old)
    for p in params:
        p.requires_grad_(False)
    return {"curve": curve, "held_kl_before": curve[0]["held_kl"], "held_kl_after": curve[-1]["held_kl"],
            "a_float_entries": n_a, "svd_tail_max": max(tails) if tails else None,
            "seconds_per_step": round(spent / max(a.steps, 1), 3)}, kept


# ---------------------------------------------------------------- recode

def code_A(stage, name, target, Gz):
    """The A half of sandbox.c_lr_mq toward `target`: (A_new = s * A_q, side of A_q, E of A under Gz)."""
    Aq, sA = stage.matquant("tetrak10", {name: (target, Gz)})[name]
    Aq = Aq.astype(np.float64)
    s = sb.refit_rows(target @ Gz, Aq, Gz)
    A = s[:, None] * Aq
    D = target - A
    return A, sA, float(np.sum((D @ Gz) * D) / np.sum((target @ Gz) * target))


class StreamBox:
    """What metric.MetricBox.metrics reads from a Sandbox: the student stream entering block L, the original
    block's output on the teacher stream, the position embeddings, the seed, the device."""

    def __init__(self, seed, device):
        self.seed, self.device, self.L = seed, device, None
        self.student = self.teacher = self.teacher_out = self.pe = None


@torch.no_grad()
def plain_hessians(block, box):
    """mean x x^T of the four inputs of the block, on the student stream, f64 on the CPU."""
    H, hooks, tok = {}, [], [0]
    for t, g in {"q": "qkv", "o": "o", "gate": "gateup", "down": "down"}.items():
        def f(_m, args, key=g):
            x = args[0].reshape(-1, args[0].shape[-1])
            H[key] = H.get(key, 0) + (x.T @ x).cpu().double()
        hooks.append(block.get_submodule(sb.ch.PATHS[t]).register_forward_pre_hook(f))
    for i in range(len(box.student)):
        block(box.student[i:i + 1], attention_mask=None, position_embeddings=box.pe)
        tok[0] += box.student.shape[1]
    for h in hooks:
        h.remove()
    return {k: ((v + v.T) / (2 * tok[0])).numpy() for k, v in H.items()}


def recode(model, coded, a, own, log, out):
    import metric as mt
    dev = sb.device_of(model)
    rev = sb.local_revision(a.model)
    files = dump_files(own.factors)
    kept = torch.load(Path(own.prepared) / "float_factors.pt", weights_only=False)
    src = json.loads((Path(own.factors).parent / "result.json").read_text())
    idx = src["calib_window_indices"][: own.hess_windows]
    calib = sb.grid(sb.split_ids(a.model, rev, "train", Path(a.cache)), 2048)[idx]
    teacher_model = sb.ch.load_model(a.model, rev).to(dev)
    for p in list(model.parameters()) + list(teacher_model.parameters()):
        p.requires_grad_(False)
    tmp = out / "tmp"
    sb.pin_matquant(tmp)
    box = StreamBox(a.seed, dev)
    ids = torch.from_numpy(calib).to(dev)
    with torch.no_grad():
        box.student = model.embed_tokens(ids)
        box.teacher = box.student.clone()
        pos = torch.arange(ids.shape[1], device=dev)[None]
        box.pe = model.rotary_emb(box.student[:1], pos)
    rows, bits_before, bits_after = [], 0, 0
    for L in coded:
        t0 = time.perf_counter()
        block, tblock = model.layers[L], teacher_model.layers[L]
        box.L = L
        with torch.no_grad():
            box.teacher_out = torch.cat([tblock(box.teacher[i:i + 1], attention_mask=None, position_embeddings=box.pe)
                                         for i in range(len(box.teacher))])
        H = plain_hessians(block, box)
        S, _, G, note = mt.MetricBox.metrics(box, block)
        ev, U = torch.linalg.eigh(G)
        M, Mi = ((U * ev.sqrt()[:, None]) @ U.mT).numpy(), ((U / ev.sqrt()[:, None]) @ U.mT).numpy()
        stage = sb.Stage({}, None, (a.seed, f"L{L}", "recode"), tmp, a.threads, a.seed)
        line = []
        for t in ("q", "k", "v", "o", "gate", "up", "down"):
            k = kept[L, t]
            f = Path(own.factors) / k["file"]
            assert f in files[L, t], (L, t, f)
            z = load_dump(f)
            Bt = z["B"] * k["d2"].numpy()
            Hx = H[{"q": "qkv", "k": "qkv", "v": "qkv", "o": "o", "gate": "gateup", "up": "gateup", "down": "down"}[t]]
            if t in "qkv":
                Hx = S[t] * (np.trace(Hx) / np.trace(S[t]))
            Gz = Bt @ sb.fd.damped(Hx, sb.fd.DAMP) @ Bt.T
            Gz = (Gz + Gz.T) / 2
            A = k["A"].numpy()
            if t == "v":
                nk, hd = M.shape[:2]
                fwd = np.einsum("gij,gjr->gir", M, A.reshape(nk, hd, -1)).reshape(A.shape)
                An, sA, E = code_A(stage, f"L{L}.{t}.A", fwd, Gz)
                An = np.einsum("gij,gjr->gir", Mi, An.reshape(nk, hd, -1)).reshape(A.shape)
            else:
                An, sA, E = code_A(stage, f"L{L}.{t}.A", A, Gz)
            before = z["bits"]
            b = [sb.mq_bits(x) for x in (sA, z["sideB"])]
            after = {kk: b[0][kk] + b[1][kk] for kk in b[0]}
            after["coded_weights"] = before["coded_weights"]
            if after != before:
                raise SystemExit(f"block {L} {t}: the recoded A does not keep the bits: {before} against {after}")
            bits_before += before["total"]
            bits_after += after["total"]
            Wn = An @ Bt
            mod = block.get_submodule(sb.ch.PATHS[t])
            W0 = mod.weight.detach().cpu().double().numpy()
            Ew = sb.e_fit(W0, Wn, Hx)
            mod.weight.copy_(torch.from_numpy(Wn.astype(np.float32)).to(dev))
            rows.append({"block": L, "type": t, "n": Wn.shape[0], "m": Wn.shape[1], "rank": Bt.shape[0],
                         "E_A_under_Gz": E, "E_W_under_H": Ew, "bits": after, "bits_dump": before,
                         "bpw_total": after["total"] / Wn.size, "E_fit": Ew, "compressor": "lr:1.0:mq:tetrak10:44"})
            line.append(f"{t} {E:.4f}/{Ew:.4f}")
        with torch.no_grad():
            for i in range(len(box.student)):
                box.student[i:i + 1] = block(box.student[i:i + 1], attention_mask=None, position_embeddings=box.pe)
            box.teacher = box.teacher_out
        log(f"block {L} recoded in {time.perf_counter() - t0:.0f} s, E of A under Gz / of W under H: "
            + " ".join(line) + f"; {note}")
    del teacher_model
    proj = sum(r["n"] * r["m"] for r in rows)
    log(f"bits of the coded products (sandbox.mq_bits, code + row scales + centroids): before {bits_before}, "
        f"after {bits_after}, {bits_after / proj:.6f} b/w over {len(rows)} matrices; identical field by field")
    return rows, {"bits_before": bits_before, "bits_after": bits_after, "bpw_code_and_row_scales": bits_after / proj}


# ---------------------------------------------------------------- main

def main(a, own):
    t_start = time.perf_counter()
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache) if a.cache else out.parent / "cache"
    a.cache = str(cache)
    log_f = open(out / "log.txt", "a")

    def log(s):
        for f in (sys.stdout, log_f):
            print(f"[{time.perf_counter() - t_start:7.1f}] {s}", file=f, flush=True)

    log(f"global_float {vars(own)} {vars(a)}")
    coded = sorted(int(f.stem.split("_")[1]) for f in Path(a.recon).glob("block_*.safetensors"))
    rev = sb.local_revision(a.model)
    windows = gt.training_windows(sb.split_ids(a.model, rev, "train", cache), a)
    test = sb.grid(sb.split_ids(a.model, rev, a.eval_split, cache), a.eval_ctx)
    if a.eval_windows != "all":
        test = test[: int(a.eval_windows)]
    model = sb.ch.load_model(a.model, rev).to(a.device)
    path = cache / (f"teacher_{rev[:12]}_wt2train_c{a.calib_len}_s{a.seq_len}_n{a.windows}_seed{a.seed}{sb.tag(a.device)}.pt")
    teacher = gt.teacher_states(model, windows, path, log)
    n = sb.load_recon(model, a.recon)
    log(f"{n} tensors of {len(coded)} blocks loaded from {a.recon}")
    res = {"own": vars(own), "args": vars(a), "revision": rev, "coded_blocks": coded}

    def save_recon():
        d = out / "recon"
        d.mkdir(exist_ok=True)
        for L in coded:
            save_file({f"layers.{L}.{k}": p.detach().contiguous().cpu() for k, p in model.layers[L].named_parameters()},
                      str(d / f"block_{L:02d}.safetensors"))

    if own.mode == "train":
        if not own.skip_before:
            res["before"] = sb.perplexity(model, test, log, "before")
            log(f"perplexity before {res['before']['ppl']:.6f}")
        got, kept = tune(model, coded, windows, teacher, a, own, log)
        res.update(got)
        if a.save_recon:
            save_recon()
            if kept:
                torch.save(kept, out / "float_factors.pt")
    else:
        head, fit = model.embed_tokens.weight.detach(), len(windows) - a.holdout
        with torch.no_grad():
            res["held_kl_before"] = float(np.mean([gt.kl_grad(gt.hidden(model, windows[i]), teacher[i].float(), head, False)[0]
                                                   for i in range(fit, len(windows))]))
        log(f"held-out KL of the prepared model {res['held_kl_before']:.5f}")
        res["recode"], res["bits"] = recode(model, coded, a, own, log, out)
        with torch.no_grad():
            res["held_kl_after"] = float(np.mean([gt.kl_grad(gt.hidden(model, windows[i]), teacher[i].float(), head, False)[0]
                                                  for i in range(fit, len(windows))]))
        log(f"held-out KL after recoding {res['held_kl_after']:.5f}")
        if a.save_recon:
            save_recon()
    res["after"] = sb.perplexity(model, test, log, "after")
    res["seconds_total"] = round(time.perf_counter() - t_start, 1)
    res["peak_rss_gb"] = round(sb.fd.rss_gb(), 2)
    (out / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    log(f"perplexity after {res['after']['ppl']:.6f} on {len(test)} windows; held-out KL "
        f"{res.get('held_kl_before', float('nan')):.5f} -> {res['held_kl_after']:.5f}; "
        f"total {res['seconds_total']} s, {sb.memory(a.device)}")


if __name__ == "__main__":
    main(ARGS, OWN)
