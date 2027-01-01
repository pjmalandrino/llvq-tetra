#!/usr/bin/env python3
"""The block stage of sandbox.py with a loss read at the output of the model, and a resume from stored
coded blocks. Exploratory; coding, stages, parameters, learning rates and streams stay sandbox.py's own.

    tailkl.py --block-loss {mse,tailkl} [--start-recon <dir> --start-block L] <any option of sandbox.py>
    tailkl.py --probe 0,7,14,20,27 --out <dir> --cache <cache>       seconds a step by depth, trains nothing

`mse` is `Sandbox._train`, untouched. `tailkl` trains the same parameters of block L on
    KL(teacher || student) of the logits, mean over --kl-positions positions of the window, plus
    --mse-weight * the token loss of the block output (positions 1 onward; default 0), plus
    --firsts-weight * the one-token term, only when --firsts is given.
Student logits: the output of block L goes through the ORIGINAL blocks L+1.., the original final norm
and the tied head, all frozen. Teacher logits: the original model on the same window; its final states
are computed once. The same rule holds at every depth. Limitation: the tail is the original one, while
the blocks after L will be coded later.

--kl-ctx C keeps the first C tokens of the window: attention is causal, so their states are exact.
Positions are drawn uniformly, position 0 included, without any special treatment.

--start-block L loads blocks 0..L-1 from --start-recon (they must hold the norms too, as --train comp
writes them), advances both streams through them, and codes the blocks from L on. Every random draw of
the block stage is keyed by (seed, block), so nothing else has to be replayed.

Phases of `tailkl` log KL on the first two held-out calibration windows. Both arms log after each block
the KL of all the held-out calibration windows through the original tail, and
at the end KL on the held-out windows of global_tune.py, with and without one global temperature.
"""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path


def parse_own(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--block-loss", choices=("mse", "tailkl"), default="tailkl")
    p.add_argument("--start-recon")
    p.add_argument("--start-block", type=int, default=0)
    p.add_argument("--kl-positions", type=int, default=512)
    p.add_argument("--kl-ctx", type=int, help="tokens of a window that a tail step reads; default all")
    p.add_argument("--mse-weight", type=float, default=0.0)
    p.add_argument("--gt-windows", type=int, default=512, help="--windows of the global stage to come")
    p.add_argument("--gt-holdout", type=int, default=16)
    p.add_argument("--probe", help="block indices, comma-separated")
    o, rest = p.parse_known_args(argv)
    if bool(o.start_block) != bool(o.start_recon):
        p.error("--start-block and --start-recon go together")
    return o, rest


if __name__ == "__main__":
    OWN, REST = parse_own(sys.argv[1:])
    os.environ["HF_HUB_OFFLINE"] = "1"
    _t = REST[REST.index("--threads") + 1] if "--threads" in REST else "4"
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_v] = _t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sandbox as sb  # noqa: E402  (first: it imports factor_duel before numpy)
import global_tune as gt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

fd = sb.fd


class TailBox(sb.Sandbox):
    own = None
    final = None          # final states of the original model on every calibration window, f16

    # ---- resume

    @torch.no_grad()
    def step_train(self):
        if self.final is None:
            self._prologue()
        return super().step_train()

    def _prologue(self):
        t0, layers = time.perf_counter(), self.model.layers
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.hooks.append(TailBox._report)
        o, a = self.own, self.train
        key = (f"streams_{Path(o.start_recon).resolve().parent.name if o.start_recon else 'none'}_L{o.start_block}"
               f"_seed{self.seed}_n{len(self.student)}_c{self.student.shape[1]}.pt")
        path = Path(a.cache or Path(a.out).parent / "cache").parent / "tailkl" / key
        saved = torch.load(path) if path.exists() else None
        for L in range(self.own.start_block):
            if self.firsts:
                self.firsts["xt"] = self.block_firsts(layers[L], self.firsts["xt"])
            if saved is None:
                self.teacher_out = self.forward_block(layers[L], self.teacher)
            f = Path(self.own.start_recon) / f"block_{L:02d}.safetensors"
            stored = sb.load_file(str(f))
            own = {f"layers.{L}.{k}": p for k, p in layers[L].named_parameters()}
            assert stored.keys() == own.keys(), f"{f}: not every parameter of the block"
            for k, w in stored.items():
                own[k].copy_(w)
            if self.save_recon:
                d = self.out / "recon"
                d.mkdir(exist_ok=True)
                shutil.copy2(f, d / f.name)
            if saved is None:
                self.student = self.forward_block(layers[L], self.student)
                self.teacher = self.teacher_out
            if self.firsts:
                self.firsts["xs"] = self.block_firsts(layers[L], self.firsts["xs"])
            self.teacher_out, self.L = None, L + 1
        if saved is not None:
            self.student, self.teacher, self.final = saved["student"], saved["teacher"], saved["final"]
            self.log(f"streams read from {path}")
        else:
            self.final = torch.stack([self._tail(self.L, self.teacher[i:i + 1], self.pe).half()
                                      for i in range(len(self.teacher))])
            if self.L:
                tmp = path.with_suffix(f".{os.getpid()}.tmp")
                torch.save({"student": self.student, "teacher": self.teacher, "final": self.final}, tmp)
                os.replace(tmp, path)
        assert torch.isfinite(self.final).all()
        drift = float((self.student - self.teacher).square().sum() / self.teacher.square().sum())
        self.log(f"{self.L} stored blocks loaded, teacher final states of {len(self.final)} windows, "
                 f"entering stream error {drift:.4f}, {time.perf_counter() - t0:.1f} s")

    # ---- the tail

    def _tail(self, first, x, pe):
        """Final states of blocks `first`.. on x (1, T, hidden)."""
        for b in self.model.layers[first:]:
            x = b(x, attention_mask=None, position_embeddings=pe)
        return self.model.norm(x)[0]

    @torch.no_grad()
    def _kl(self, block, idx, stride=8):
        """KL a token over every `stride`-th position of these windows."""
        head, out = self.model.embed_tokens.weight, []
        for i in idx:
            y = block(self.student[i:i + 1], attention_mask=None, position_embeddings=self.pe)
            h = self._tail(self.L + 1, y, self.pe)[::stride]
            out.append(gt.kl_grad(h, self.final[i][::stride].float(), head, False)[0])
        return float(np.mean(out))

    def _report(self, L, block, *_):
        N = len(self.student)
        kl = self._kl(block, range(N - self.train.holdout, N))
        self.phases[-1].append({"phase": "held-out KL through the original tail", "kl": kl})
        self.log(f"block {L} held-out KL through the original tail {kl:.5f}")

    # ---- the loss

    def _train(self, block, name, weights, scales, steps, order, held, shown):
        o, a = self.own, self.train
        if o.block_loss == "mse":
            return super()._train(block, name, weights, scales, steps, order, held, shown)
        if not getattr(self, "_draws", None) or self._draws[0] != self.L:
            self._draws = (self.L, fd.rng_for(self.seed, self.L, "positions"))
        rng = self._draws[1]
        row = {"phase": name, "steps": steps, "float_matrices": len(weights)}
        t0 = time.perf_counter()
        row["kl_before"], row["held_before"] = self._kl(block, held[:2]), self._loss(block, held)
        self.clock.add("losses", t0)
        t0 = time.perf_counter()
        params = weights + scales
        for p in params:
            p.requires_grad_(True)
        groups = [{"params": g, "lr": lr} for g, lr in ((weights, a.lr_w), (scales, a.lr_s)) if g]
        opt = torch.optim.Adam(groups)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.5 * (1 + np.cos(np.pi * t / max(steps, 1))))
        seen = []
        for _ in range(steps):
            seen.append(self._step(block, next(order), rng))
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
        for p in params:
            p.requires_grad_(False)
        row["train_kl"] = float(np.mean(seen))
        row["seconds_per_step"] = round(self.clock.add("train", t0) / max(steps, 1), 3)
        t0 = time.perf_counter()
        row["kl_after"], row["held_after"] = self._kl(block, held[:2]), self._loss(block, held)
        if self.firsts:
            row["firsts_after"] = self._loss_firsts(block)
        self.clock.add("losses", t0)
        self.phases[-1].append(row)
        self.log(f"block {self.L} phase {name}: held-out KL {row['kl_before']:.5f} -> {row['kl_after']:.5f}, "
                 f"train KL {row['train_kl']:.5f}, held-out block error without the first position "
                 f"{row['held_before'][1]:.5f} -> {row['held_after'][1]:.5f}, {row['seconds_per_step']:.2f} s a step" +
                 (f"; firsts held out {row['firsts_after'][1]}" if self.firsts else ""))

    def _step(self, block, i, rng):
        """One backward pass on window i; returns the KL of its sampled positions."""
        o, a = self.own, self.train
        T = min(o.kl_ctx or self.student.shape[1], self.student.shape[1])
        pe = tuple(p[:, :T] for p in self.pe)
        pick = torch.from_numpy(np.sort(rng.choice(T, min(o.kl_positions, T), replace=False)))
        with torch.enable_grad():
            y = block(self.student[i:i + 1, :T], attention_mask=None, position_embeddings=pe)
            h = self._tail(self.L + 1, y, pe)[pick]
            kl, g = gt.kl_grad(h.detach(), self.final[i][pick].float(), self.model.embed_tokens.weight, True)
            roots, grads = [h], [g]
            if o.mse_weight:
                want = self.teacher_out[i:i + 1, :T]
                roots.append(o.mse_weight * ((y - want).square().mean(-1) / want.square().mean(-1))[:, 1:].mean())
                grads.append(None)
            if self.firsts:
                f, b = self.firsts, next(self.firsts["order"])
                roots.append(a.firsts_weight * F.mse_loss(self.block_firsts(block, f["xs"][b]), f["yt"][b])
                             / f["yt"][b].square().mean())
                grads.append(None)
            torch.autograd.backward(roots, grads)
        return kl


@torch.no_grad()
def global_held_kl(model, a, o, log):
    """KL on the held-out windows of the global stage (seed 0 whatever the block seed), then the same with
    the one temperature that minimises it on the first half, read on the second half."""
    rev = sb.local_revision(a.model)
    cache = Path(a.cache) if a.cache else Path(a.out).parent / "cache"
    g = argparse.Namespace(calib_len=2048, seq_len=512, seed=0, windows=o.gt_windows)
    w = gt.training_windows(sb.split_ids(a.model, rev, "train", cache), g)[-o.gt_holdout:]
    path = cache / f"teacher_{rev[:12]}_wt2train_c2048_s512_n{o.gt_windows}_seed0.pt"
    if not path.exists():
        log(f"{path.name} missing: no KL on the global held-out windows")
        return None
    ht, head = torch.load(path)[-o.gt_holdout:].float(), model.embed_tokens.weight
    hs = [gt.hidden(model, x) for x in w]
    kl = [gt.kl_grad(h, t, head, False)[0] for h, t in zip(hs, ht)]
    grid, half = np.arange(0.5, 1.31, 0.1), len(hs) // 2
    fit = [np.mean([gt.kl_grad(h[::4] * s, t[::4], head, False)[0] for h, t in zip(hs[:half], ht)]) for s in grid]
    s = float(grid[int(np.argmin(fit))])
    out = {"held_kl": float(np.mean(kl)), "logit_scale": s, "held_kl_half2": float(np.mean(kl[half:])),
           "held_kl_half2_scaled": float(np.mean([gt.kl_grad(h * s, t, head, False)[0]
                                                  for h, t in zip(hs[half:], ht[half:])]))}
    log(f"global held-out KL {out['held_kl']:.5f}; second half {out['held_kl_half2']:.5f}, with logits times "
        f"{s:.1f} (chosen on the first half) {out['held_kl_half2_scaled']:.5f}")
    return out


def probe(o, a):
    """Seconds of one `tailkl` step by depth, on the original model, and a check of its gradient."""
    torch.set_num_threads(a.threads)
    cache = Path(a.cache) if a.cache else Path(a.out).parent / "cache"
    rev = sb.local_revision(a.model)
    w = sb.grid(sb.split_ids(a.model, rev, "train", cache), a.seq_len)[:2]
    model = sb.ch.load_model(a.model, rev)
    box = TailBox(model, "*=fp", a.out, threads=a.threads, train=a)
    box.own = o
    box.start(w)
    for p in model.parameters():
        p.requires_grad_(False)
    states, x = [], box.student
    with torch.no_grad():
        for b in model.layers:
            states.append(x)
            x = box.forward_block(b, x)
        box.final = torch.stack([box._tail(len(model.layers), y[None], box.pe).half() for y in x])
        full = gt.hidden(model, w[0])
    print(f"tail against the full model, rel {float((box.final[0].float() - full).norm() / full.norm()):.1e}")
    for L in map(int, o.probe.split(",")):
        box.L, block = L, model.layers[L]
        noise = torch.randn(states[L].shape, generator=torch.Generator().manual_seed(L))
        box.student = states[L] + 0.3 * noise * states[L].square().mean(-1, keepdim=True).sqrt()
        W, times = block.mlp.down_proj.weight, []
        W.requires_grad_(True)
        for _ in range(3):
            t0, W.grad = time.perf_counter(), None
            kl = box._step(block, 0, np.random.default_rng(5))
            times.append(time.perf_counter() - t0)
        g = W.grad.clone()
        W.requires_grad_(False)
        d, moved = g / g.norm(), []
        eps = 1e-2 * float(W.norm()) * 0.1
        with torch.no_grad():
            for s in (1, -1):
                W.add_(s * eps * d)
                T = min(o.kl_ctx or a.seq_len, a.seq_len)
                pe = tuple(p[:, :T] for p in box.pe)
                pick = torch.from_numpy(np.sort(np.random.default_rng(5).choice(T, min(o.kl_positions, T), replace=False)))
                y = block(box.student[:1, :T], attention_mask=None, position_embeddings=pe)
                moved.append(gt.kl_grad(box._tail(L + 1, y, pe)[pick], box.final[0][pick].float(),
                                        model.embed_tokens.weight, False)[0])
                W.sub_(s * eps * d)
        print(f"block {L}: KL {kl:.4f}, steps {', '.join(f'{t:.2f}' for t in times)} s, slope along the gradient "
              f"{float(g.norm()):.5f} analytic, {(moved[0] - moved[1]) / 2 / eps:.5f} by differences", flush=True)
    print(f"peak RSS {fd.rss_gb():.2f} GB")


def main(o, rest):
    a = sb.parse_args(rest)
    if o.probe:
        return probe(o, a)
    if a.train != "comp" or a.load_recon or a.intra != "seq" or not a.holdout:
        raise SystemExit("want --train comp, --holdout at least 1, no --load-recon")
    if o.start_block and a.blocks is None:
        a.blocks = 28 - o.start_block      # sandbox.run counts the blocks it codes
    TailBox.own = o
    a.tailkl = vars(o)                     # result.json stores the arguments
    sb.Sandbox = TailBox
    plain = sb.perplexity

    def with_kl(model, windows, log, label):
        if label == "compressed":
            got = global_held_kl(model, a, o, log)
            (Path(a.out) / "held_kl.json").write_text(sb.json.dumps(got, indent=1) + "\n")
        return plain(model, windows, log, label)

    sb.perplexity = with_kl
    sb.run(a)


if __name__ == "__main__":
    main(OWN, REST)
