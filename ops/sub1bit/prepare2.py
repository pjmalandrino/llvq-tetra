#!/usr/bin/env python3
"""Second round of the preparation: prepare.py's factors and coder on one timeline a block, so that arms with
different mechanisms and schedules cost the same number of training steps. Exploratory.

    prepare2.py --mode {free,prox,admm,ste} --total T --pull p0,p1,p2,p3 --freeze f0,f1,f2,f3 <options of sandbox.py>

After sandbox's `0 float` phase the seven matrices become A B^T and a block trains T steps. Stage k of
q+k+v | o | gate+up | down is free (plain full-precision factors) before step pk, prepared by --mode from pk
to fk, coded at fk by the real coder and frozen; from there only its scales train, as in sandbox.py. T counts
the steps before and after coding, so the plain control and any arm compare at one T. Adam and the
cosine rate restart at each freeze (sandbox's phases); --one-cosine keeps one schedule over T.

    free   nothing before fk. `--total 112 --pull 64,76,88,100 --freeze 64,76,88,100` is prepare.py --prep control
    prox   every --refresh steps Z = coder(w); after each step w += mu (Z - w)
    admm   Z = coder(w + u), u += w - Z at every refresh; after each step w += mu (Z - u - w)
    ste    the forward pass uses Z = coder(w), re-coded every --refresh steps, and its row and column scales; the
           gradient goes to w. --ste-offset uses w + (Z - w) with the bracket frozen at the last coding

mu = --prox-max * (progress of the stage between pk and fk)^--prox-power.
--refit always: A is refitted by least squares on the coded B before it is coded (c_lr_mq). never: the
current A is coded as it stands. --flat-h gives the coder a flat Hessian at the refreshes (no feedback, so Z is a
nearest-word function of w); the coding at fk always uses the real one unless --flat-final.
--init-code: at pk the stage is coded as c_lr_mq does (real Hessian, refit) and w := Z; every later coding of it, the
last one included, is the nearest word (flat Hessian, no refit). The feedback coder redraws most words when its input
moves a little; the nearest word changes only when w leaves its cell, so a code can be trained step by step.
--keep-z freezes at fk the last refreshed Z instead of coding again.
--prep-only freezes the uncoded factors at fk in place of the coded ones.
"""
import argparse
import os
import sys
import time
from pathlib import Path


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    four = lambda s: [int(v) for v in s.split(",")]
    p.add_argument("--mode", choices=("free", "prox", "admm", "ste"), required=True)
    p.add_argument("--total", type=int, default=112)
    p.add_argument("--pull", type=four, default=[0, 0, 0, 0])
    p.add_argument("--freeze", type=four, default=[64, 76, 88, 100])
    p.add_argument("--refresh", type=int, default=8)
    p.add_argument("--prep-lr", type=float, default=1e-2, help="Adam rate relative to the rms of each factor")
    p.add_argument("--prox-max", type=float, default=0.1)
    p.add_argument("--prox-power", type=float, default=2.0)
    p.add_argument("--refit", choices=("always", "never"), default="always")
    p.add_argument("--ste-offset", action="store_true")
    p.add_argument("--flat-h", action="store_true")
    p.add_argument("--flat-final", action="store_true")
    p.add_argument("--init-code", action="store_true")
    p.add_argument("--init-feedback", action="store_true", help="with --init-code: the later codings of a stage "
                   "keep the real Hessian (w starts on the code, so the feedback starts from a zero error)")
    p.add_argument("--keep-z", action="store_true")
    p.add_argument("--one-cosine", action="store_true")
    p.add_argument("--prep-only", action="store_true")
    o, rest = p.parse_known_args(argv)
    if len(o.pull) != 4 or len(o.freeze) != 4 or any(a > b for a, b in zip(o.pull, o.freeze)) \
            or max(o.freeze) > o.total or o.freeze != sorted(o.freeze):
        p.error("want four pull and four increasing freeze steps, pull <= freeze <= total")
    o.prep = o.mode           # what prepare.main reads
    return o, rest


if __name__ == "__main__":
    PREP, REST = parse()
    for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_k] = REST[REST.index("--threads") + 1] if "--threads" in REST else "4"
    os.environ["HF_HUB_OFFLINE"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare as p1  # noqa: E402
import sandbox as sb  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

fd, ch, TYPES, STAGES, rel2 = sb.fd, sb.ch, sb.TYPES, sb.STAGES, p1.rel2


class Latent(p1.Factored):
    """Factored, with the coded forward pass of `ste` once `za` is set."""
    za = zb = ua = ub = s1 = s2 = None
    offset = False
    live = False                  # True: forward through the code

    def set_z(self, Za, Zb):
        self.za = torch.from_numpy((Za / self.ca).astype(np.float32))
        self.zb = torch.from_numpy((Zb / self.cb).astype(np.float32))
        self.da, self.db = self.za - self.a.detach(), self.zb - self.b.detach()

    def forward(self, x):
        if not self.live:
            return super().forward(x)
        if self.offset:
            a, b = self.a + self.da, self.b + self.db
        else:
            a, b = self.za + (self.a - self.a.detach()), self.zb + (self.b - self.b.detach())
        return F.linear(F.linear(x * self.s2, b[:, : self.m]), a) * (self.ca * self.cb) * self.s1


class Box2(p1.PrepBox):

    def code2(self, facs, Hs, refit):
        """PrepBox.code when refit; else B and A are coded as they stand, A under Zb H Zb^T."""
        if refit:
            return self.code(facs, Hs)
        st = sb.Stage({}, None, None, self.tmp, self.threads, self.seed)
        gotB = st.matquant(self.arm, {f"{t}.B": (B, p1.pad_hessian(Hs[t], B.shape[1])) for t, (_, B) in facs.items()})
        G = {}
        for t in facs:
            Zb, m = gotB[f"{t}.B"][0].astype(np.float64), len(Hs[t])
            g = Zb[:, :m] @ (fd.damped(Hs[t], fd.DAMP) @ Zb[:, :m].T)
            G[t] = (g + g.T) / 2
        gotA = st.matquant(self.arm, {f"{t}.A": (A, G[t]) for t, (A, _) in facs.items()})
        out = {}
        for t, (A, _) in facs.items():
            (Zb, sB), (Aq, sA) = gotB[f"{t}.B"], gotA[f"{t}.A"]
            Zb, Aq = Zb.astype(np.float64), Aq.astype(np.float64)
            s = sb.refit_rows(A @ G[t], Aq, G[t])
            b = [sb.mq_bits(x) for x in (sA, sB)]
            bits = {k: b[0][k] + b[1][k] for k in b[0]}
            bits["coded_weights"] = len(Aq) * len(Hs[t])
            out[t] = (s[:, None] * Aq, Zb, bits,
                      {"rank": len(Zb), "proxy_rel_B": sB["proxy_rel"], "proxy_rel_A": sA["proxy_rel"]})
        return out

    @torch.no_grad()
    def step_train(self):
        a, o, L, block = self.train, self.prep, self.L, self.model.layers[self.L]
        mods = {t: block.get_submodule(p) for t, p in ch.PATHS.items()}
        parents = {t: (block.self_attn if t in "qkvo" else block.mlp) for t in TYPES}
        norms = [block.input_layernorm.weight, block.post_attention_layernorm.weight]
        for p in block.parameters():
            p.requires_grad_(False)
        W0 = {t: mods[t].weight.numpy().copy() for t in TYPES}
        N, t0 = len(self.student), time.perf_counter()
        held, fit = list(range(N - a.holdout, N)), list(range(N - a.holdout))
        shown = fit[: a.loss_windows or a.holdout or len(fit)]
        rng = fd.rng_for(self.seed, L, "train")

        def cycle():
            while True:
                yield from (int(i) for i in rng.permutation(fit))

        order = cycle()
        self.teacher_out = self.forward_block(block, self.teacher)
        if self.firsts:
            f = self.firsts
            f["yt"] = self.block_firsts(block, f["xt"])
            f["entering"] = float((f["xs"] - f["xt"])[f["fit"]:].square().sum() / f["xt"][f["fit"]:].square().sum())
            pick, size = fd.rng_for(self.seed, L, "firsts"), min(a.firsts_batch, f["fit"])

            def batches():
                while True:
                    p = torch.from_numpy(pick.permutation(f["fit"]))
                    yield from (p[b:b + size] for b in range(0, f["fit"] - size + 1, size))

            f["order"] = batches()
        self.y2 = float(np.mean([float(y.square().mean()) for y in self.teacher_out]))
        self.clock.add("teacher", t0)
        self.phases.append([])
        if self.student is not self.teacher:
            self._train(block, "0 float", [mods[t].weight for t in TYPES], norms, a.steps0, order, held, shown)

        # ---- factors
        Hs = self._hessians(block, mods)
        lat, cur = {}, {}
        t0 = time.perf_counter()
        for t in TYPES:
            W = mods[t].weight.numpy()
            r = sb.budget_rank(self.bpw, self.word / fd.BLOCK, *W.shape, fd.BLOCK)
            lat[t] = Latent(*self._fit(W, Hs[t], r, (self.seed, f"L{L}.{t}", "prep", 0)), W.shape[1], a.lr_w / o.prep_lr)
            lat[t].offset = o.ste_offset
            cur[t] = lat[t]
            setattr(parents[t], f"{t}_proj", cur[t])
        self.clock.add("prep factorize", t0)

        stage_of = {t: k for k, s in enumerate(STAGES) for t in s}
        s1 = {t: torch.ones(W0[t].shape[0]) for t in TYPES}
        s2 = {k: torch.ones(W0[s[0]].shape[1]) for k, s in enumerate(STAGES)}
        frozen, prepared, row = set(), {}, {"phase": f"timeline {o.mode}", "refreshes": [], "freezes": [], "loss": []}
        joint = o.mode == "free" or min(o.freeze) >= max(o.pull)
        first_row = len(self.rows)

        def scaled(H, k):
            v = s2[k].detach().numpy().astype(np.float64)
            return H * v[:, None] * v[None, :]

        def folded(t):
            P = torch.from_numpy(lat[t].product().astype(np.float32))
            return s1[t].detach()[:, None] * P * s2[stage_of[t]].detach()

        def snapshot(types):
            prepared.update({f"{ch.PATHS[t]}.weight": folded(t).clone() for t in types})
            prepared.update({k: p.detach().clone() for k, p in block.named_parameters() if "layernorm" in k
                             or "norm" in k})

        def pulled(t, step):
            k = stage_of[t]
            return o.mode != "free" and k not in frozen and o.pull[k] <= step

        def adam():
            w = [p for t in TYPES if stage_of[t] not in frozen for p in (lat[t].a, lat[t].b)]
            s = [v for t in TYPES if stage_of[t] in frozen or lat[t].live for v in (s1[t],)]
            s += [s2[k] for k in range(4) if k in frozen or lat[STAGES[k][0]].live]
            for p in w + s + norms:
                p.requires_grad_(True)
            groups = [{"params": g, "lr": lr, "top": lr} for g, lr in ((w, a.lr_w), (s + norms, a.lr_s)) if g]
            return torch.optim.Adam(groups), w + s + norms

        def losses():
            return {"held": self._loss(block, held)[1], "train": self._loss(block, shown)[1],
                    "firsts_held": self._loss_firsts(block)[1] if self.firsts else None}

        def refresh(types, step):
            t0 = time.perf_counter()
            Hs = self._hessians(block, cur)
            fac = {}
            for t in types:
                f = lat[t]
                ua, ub = (0, 0) if f.ua is None else (f.ua, f.ub)
                fac[t] = tuple((p + u).detach().numpy().astype(np.float64) * c
                               for p, u, c in ((f.a, ua, f.ca), (f.b, ub, f.cb)))
            Hc = {t: scaled(Hs[t], stage_of[t]) for t in types}
            flat = {t: np.eye(len(H)) * np.mean(np.diag(H)) for t, H in Hc.items()}
            first = [t for t in types if o.init_code and lat[t].za is None]
            later = [t for t in types if t not in first]
            got = self.code2({t: fac[t] for t in first}, Hc, True) if first else {}
            if later:
                near = o.flat_h or o.init_code and not o.init_feedback
                got.update(self.code2({t: fac[t] for t in later}, flat if near else Hc,
                                      o.refit == "always" and not o.init_code))
            info = {}
            for t, g in got.items():
                f = lat[t]
                m, (A, B), old = f.m, f.factors(), None if f.za is None else (f.za, f.zb)
                E = sb.e_fit(A @ B[:, :m], g[0] @ g[1][:, :m], Hc[t])
                f.set_z(g[0], g[1])
                if t in first:
                    f.a.copy_(f.za)
                    f.b.copy_(f.zb)
                    f.set_z(g[0], g[1])
                v = {"w_to_Z_A": rel2(A, g[0]), "w_to_Z_B": rel2(B, g[1]), "E_move": E}
                if old:
                    v["Z_change_A"] = float((f.za - old[0]).square().sum() / f.za.square().sum())
                    v["Z_change_B"] = float((f.zb - old[1]).square().sum() / f.zb.square().sum())
                if o.mode == "admm":
                    if f.ua is None:
                        f.ua, f.ub = torch.zeros_like(f.a), torch.zeros_like(f.b)
                    f.ua += f.a.detach() - f.za
                    f.ub += f.b.detach() - f.zb
                    v["u_A"] = float(f.ua.square().sum() / f.a.square().sum())
                    v["u_B"] = float(f.ub.square().sum() / f.b.square().sum())
                if o.mode == "ste":
                    f.s1, f.s2, f.live = s1[t], s2[stage_of[t]], True
                info[t] = {k: round(x, 5) for k, x in v.items()}
            self.clock.add("prep coder", t0)
            keys = sorted({k for v in info.values() for k in v})
            row["refreshes"].append({"step": step, "by_type": info})
            self.log(f"    step {step:3d} loss {np.mean(row['loss'][-o.refresh:]) if row['loss'] else 0:.4f} "
                     f"refresh {'+'.join(types)}: " +
                     ", ".join(f"{k} {np.mean([v[k] for v in info.values() if k in v]):.4f}" for k in keys))

        def freeze(k):
            types = STAGES[k]
            t0 = time.perf_counter()
            H = self._hessian(self._inputs_of(block, cur[types[0]]))
            self.clock.add("capture", t0)

            def coder(stage, names):
                ts, out = [n.split(".")[1] for n in names], {}
                Hc = scaled(stage.H, k)
                trained = o.init_code and lat[types[0]].za is not None
                give = np.eye(len(Hc)) * np.mean(np.diag(Hc)) if o.flat_final or trained and not o.init_feedback else Hc
                got = self.code2({t: lat[t].factors() for t in ts}, {t: give for t in ts}, o.refit == "always" and not trained)
                for t, (Za, Zb, bits, info) in got.items():
                    if o.keep_z and lat[t].za is not None:      # the same word count, hence the same bits
                        Za = lat[t].za.numpy().astype(np.float64) * lat[t].ca
                        Zb = lat[t].zb.numpy().astype(np.float64) * lat[t].cb
                    What, m = Za @ Zb[:, :len(H)], len(H)
                    A, B = lat[t].factors()
                    v1, v2 = s1[t].detach().numpy(), s2[k].detach().numpy()
                    out[f"L{L}.{t}"] = (What, bits, dict(
                        info, E_move=sb.e_fit(A @ B[:, :m], What, Hc),
                        E_vs_original=sb.e_fit(W0[t], v1[:, None] * What * v2, H)))
                return out

            self.fn = dict.fromkeys(self.fn, coder)
            for t in types:
                mods[t].weight.copy_(torch.from_numpy(lat[t].product().astype(np.float32)))
            if o.prep_only:
                recon = {t: torch.from_numpy(lat[t].product().astype(np.float32)) for t in types}
            else:
                recon = self._compress(L, mods, types, H)
            frozen.add(k)
            for t in types:
                cur[t] = sb.ScaledLinear(recon[t], s2[k])
                cur[t].s1 = s1[t]
                setattr(parents[t], f"{t}_proj", cur[t])

        # ---- the timeline
        T, starts = o.total, sorted({0, o.total, *([] if o.one_cosine else o.freeze + o.pull)})
        opt = params = None
        row["before"] = losses()
        for step in range(T + 1):
            due = [k for k in range(4) if o.freeze[k] == step]
            again = opt is None or bool(due)
            if due:
                for p in params or []:
                    p.requires_grad_(False)
                if joint and not frozen:
                    row["prepared_uncoded_forward"] = self._with_latents(block, lat, parents, cur, folded, losses)
                    snapshot(TYPES)
                for k in due:
                    b = losses()
                    if not joint:
                        snapshot(STAGES[k])
                    freeze(k)
                    row["freezes"].append({"stage": k, "step": step, "before": b, "after": losses()})
            if step == T:
                break
            now = [t for t in TYPES if pulled(t, step)]
            fresh = [t for t in now if (step - o.pull[stage_of[t]]) % o.refresh == 0]
            if fresh:
                for p in params or []:
                    p.requires_grad_(False)
                was = [t for t in TYPES if lat[t].live]
                refresh(fresh, step)
                again = again or was != [t for t in TYPES if lat[t].live]
                if not again:
                    for p in params:
                        p.requires_grad_(True)
            if again:
                opt, params = adam()
            t0 = time.perf_counter()
            lo = max(s for s in starts if s <= step)
            hi = min(s for s in starts if s > step)
            for g in opt.param_groups:
                g["lr"] = g["top"] * 0.5 * (1 + np.cos(np.pi * (step - lo) / (hi - lo)))
            with torch.enable_grad():
                loss = self._step_loss(block, next(order))
                loss.backward()
            row["loss"].append(round(float(loss), 5))
            opt.step()
            opt.zero_grad(set_to_none=True)
            if o.mode in ("prox", "admm"):
                for t in now:
                    g, k = lat[t], stage_of[t]
                    mu = o.prox_max * ((step + 1 - o.pull[k]) / (o.freeze[k] - o.pull[k])) ** o.prox_power
                    g.a.lerp_(g.za if g.ua is None else g.za - g.ua, mu)
                    g.b.lerp_(g.zb if g.ub is None else g.zb - g.ub, mu)
            self.clock.add("prep train", t0)
        for p in params:
            p.requires_grad_(False)
        row["after"] = losses()
        self.phases[-1].append(row)
        d = self.out / "recon_prepared"
        d.mkdir(exist_ok=True)
        sb.save_file({f"layers.{L}.{k}": p.contiguous() for k, p in prepared.items()}, str(d / f"block_{L:02d}.safetensors"))
        self.log(f"block {L} timeline {o.mode}, {T} steps: " + sb.json.dumps(
            {"before": row["before"], "prepared_uncoded": row.get("prepared_uncoded_forward"), "after": row["after"]}))
        self.log("    freezes (held out, before -> after coding): " + ", ".join(
            f"{'+'.join(STAGES[v['stage']])}@{v['step']} {v['before']['held']:.4f} -> {v['after']['held']:.4f}"
            for v in row["freezes"]))

        # ---- as sandbox.step_train
        for t in TYPES:
            mods[t].weight.copy_(cur[t].fold())
            setattr(parents[t], f"{t}_proj", mods[t])
        for r in self.rows[first_row:]:
            sb.charge_scales(r)
        t0 = time.perf_counter()
        if self.student is self.teacher:
            self.student = self.student.clone()
        for i in range(N):
            self.student[i:i + 1] = block(self.student[i:i + 1], attention_mask=None, position_embeddings=self.pe)
        if self.firsts:
            f = self.firsts
            f["xs"], f["xt"], f["yt"] = self.block_firsts(block, f["xs"]), f["yt"], None
            leaving = float((f["xs"] - f["xt"])[f["fit"]:].square().sum() / f["xt"][f["fit"]:].square().sum())
            self.phases[-1].append({"phase": "firsts stream, held out", "entering": f["entering"], "leaving": leaving})
        self.clock.add("capture", t0)
        drift = sum(float((x - y).square().sum()) for x, y in zip(self.student, self.teacher_out)) \
            / (self.y2 * self.student.numel())
        if self.save_recon:
            d = self.out / "recon"
            d.mkdir(exist_ok=True)
            sb.save_file({f"layers.{L}.{k}": p.detach().contiguous() for k, p in block.named_parameters()},
                         str(d / f"block_{L:02d}.safetensors"))
        self.teacher, self.teacher_out = self.teacher_out, None
        self.L += 1
        self.log(f"block {L} done: |student - teacher|^2 / |teacher|^2 {drift:.4f}, "
                 f"clock {sb.json.dumps({k: round(v, 1) for k, v in self.clock.items()})}, "
                 f"peak RSS {fd.rss_gb():.2f} GB")
        return drift

    def _with_latents(self, block, lat, parents, cur, folded, losses):
        """The block losses with every matrix in its uncoded factors, scales included."""
        for t in TYPES:
            m = torch.nn.Linear(1, 1, bias=False)
            m.weight = torch.nn.Parameter(folded(t), requires_grad=False)
            setattr(parents[t], f"{t}_proj", m)
        out = losses()
        for t in TYPES:
            setattr(parents[t], f"{t}_proj", cur[t])
        return out


if __name__ == "__main__":
    p1.PrepBox = Box2
    p1.main(PREP, REST)
