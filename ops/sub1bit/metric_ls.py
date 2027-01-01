#!/usr/bin/env python3
"""sandbox.py with the derived metric of metric.py on q, k, v and a closed-form `down`, each on its own switch.
Exploratory.

    metric_ls.py [--metric] [--ls-down [--dose]] <any option of sandbox.py, --train comp>

No switch: sandbox.py itself, its own class and its own `run`.

--metric    metric.MetricBox as it stands: q, k, v coded under the metric of their error at the block output, o
            carrying the inverse gauge of v. It touches the q+k+v stage only.
--ls-down   Just before `down` is coded it becomes D*, the minimiser of the loss the stage trains (token loss on
            positions 1 onward plus --firsts-weight times the one-token loss) plus ridge x |D - D0|^2, D0 being the
            matrix as it stands. The block output is h + D z, so the target of D z is the original block output less
            the student's own h: the error of the incoming stream is part of it. The coder then works under the Hessian
            of that loss, sum w z z^T, since loss(D) = loss(D*) + tr((D - D*) C (D - D*)^T) for the unridged D*.
            Ridge rule: ten values a decade apart, 1e-8 to 1e1 times the mean diagonal of C, and "leave D0 alone"; the
            one kept has the lowest value of that same loss on the --holdout windows and held-out one-token sequences.
            If D0 is kept, `down` is coded exactly as without the switch.
            The mechanism is LoaQ's (2509.06297), which sets its strength by hand; see also QEP and LPCD.
--dose      Code D0 + beta (D* - D0) for beta 0, 1/2, 1 and keep the one with the lowest KL(original || student) on
            the --holdout windows, one position in KL_STRIDE, read through the ORIGINAL blocks after this one.
            Beta 0 is coded under the plain Hessian, as without --ls-down. The choice precedes the scale training
            that follows the coding of `down`.

Neither solve nor dose adds a bit. The --holdout windows choose the ridge and the dose, so their logged loss is no
longer untouched data; the validation perplexity is.
"""
import argparse
import os
import sys
import time
from pathlib import Path


def parse_own(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--metric", action="store_true", help="derived metric for q, k, v")
    p.add_argument("--ls-down", action="store_true", help="closed-form down, ridge chosen on held-out data")
    p.add_argument("--dose", action="store_true", help="strength of the correction chosen a block by KL; wants --ls-down")
    own, rest = p.parse_known_args(argv)
    if own.dose and not own.ls_down:
        p.error("--dose wants --ls-down")
    return own, rest


if __name__ == "__main__":
    OWN, REST = parse_own(sys.argv[1:])
    os.environ["HF_HUB_OFFLINE"] = "1"
    _p = argparse.ArgumentParser(add_help=False)      # as sandbox.py: before numpy and torch are imported
    _p.add_argument("--threads", type=int, default=4)
    for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_v] = str(_p.parse_known_args(REST)[0].threads)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sandbox as sb  # noqa: E402  (first: it imports factor_duel before numpy)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import global_tune as gt  # noqa: E402
import metric as mt  # noqa: E402

KL_STRIDE = 4      # cost only: positions read for the dose
DOSES = (0.0, 0.5, 1.0)


class DownLS:
    """Mixin over Sandbox or MetricBox: overrides the coding of `down` and nothing else."""
    dose = False
    final = None              # original final states of the held-out windows

    def _compress(self, L, mods, stage_types, H):
        if tuple(stage_types) != ("down",):
            return super()._compress(L, mods, stage_types, H)
        D0 = mods["down"].weight.detach().cpu().clone()
        D, C, held = self._solve(L, mods["down"], D0)
        if D is None:
            return super()._compress(L, mods, stage_types, H)
        if not self.dose:
            return super()._compress(L, {"down": mt.Fake(D.numpy())}, stage_types, C)
        tried = []
        for beta in DOSES:
            W = D0 + beta * (D - D0)
            recon = super()._compress(L, {"down": mt.Fake(W.numpy())}, stage_types, H if beta == 0 else C)
            row = self.rows.pop()
            t0 = time.perf_counter()
            tried.append((self._tail_kl(L, recon["down"], held), beta, recon, row))
            self.clock.add("dose", t0)
        kl, beta, recon, row = min(tried, key=lambda x: x[0])
        row["dose"], row["dose_kl"] = beta, {str(b): k for k, b, *_ in tried}
        self.rows.append(row)
        self.log(f"block {L} dose {beta}: held-out KL through the original tail "
                 + ", ".join(f"beta {b} {k:.5f}" for k, b, *_ in tried))
        return recon

    def _solve(self, L, mod, D0):
        """(D* or None, Hessian of the loss, [(z, h) of each held-out window])"""
        t0, a, block, f = time.perf_counter(), self.train, self.model.layers[L], self.firsts
        N, m = len(self.student), mod.in_features
        fit, W = N - a.holdout, D0.double()
        C, R, held, states = torch.zeros(m, m, dtype=torch.float64), torch.zeros_like(W), [], []
        pairs = lambda x, pe, want: mt.MetricBox._pairs(self, block, mod, x, pe, want)
        for i in range(N):
            y = self.teacher_out[i:i + 1]
            z, r = pairs(self.student[i:i + 1], self.pe, y)
            if i >= fit:
                states.append((z[0], y[0] - r[0]))
            s = y[0, 1:].square().sum(-1, keepdim=True).rsqrt()
            z, r = z[0, 1:] * s, r[0, 1:] * s
            if i < fit:
                C += (z.T @ z).cpu().double() / (fit * len(z))
                R += (r.T @ z).cpu().double() / (fit * len(z))
            else:
                held.append((z, r, 1 / (a.holdout * len(z))))
        if f:
            z, r = pairs(f["xs"], self.pe1, f["yt"])
            for c in (slice(None, f["fit"]), slice(f["fit"], None)):
                q = a.firsts_weight / float(f["yt"][c].square().sum())
                if c.start is None:
                    C += q * (z[c, 0].T @ z[c, 0]).cpu().double()
                    R += q * (r[c, 0].T @ z[c, 0]).cpu().double()
                else:
                    held.append((z[c, 0], r[c, 0], q))
        C = mt.sym(C)
        ev, U = torch.linalg.eigh(C)
        G = (R - W @ C) @ U
        cost = lambda P: sum(q * float((z @ P.to(z.device).T - r).square().sum()) for z, r, q in held)
        base = low = cost(D0)
        best, ridge = None, None
        for e in range(-8, 2):
            P = (W + (G / (ev.clamp_min(0) + 10.0 ** e * float(ev.mean()))) @ U.T).float()
            c = cost(P)
            if c < low:
                best, ridge, low = P, 10.0 ** e, c
        self.clock.add("solve down", t0)
        self.phases[-1].append({"phase": "solve down", "held_before": base, "held_after": low, "ridge": ridge})
        self.log(f"block {L} solve down: held-out loss {base:.5f} -> {low:.5f}, ridge "
                 f"{'none, matrix kept' if best is None else f'{ridge:.0e} of the mean diagonal'}, "
                 f"{time.perf_counter() - t0:.1f} s")
        return best, C.numpy(), states

    def _tail(self, L, x):
        for b in self.model.layers[L + 1:]:
            x = b(x, attention_mask=None, position_embeddings=self.pe)
        return self.model.norm(x)[0, ::KL_STRIDE]

    def _tail_kl(self, L, D, held):
        head, fit, D = self.model.embed_tokens.weight, len(self.student) - len(held), D.to(self.device)
        if self.final is None:
            self.final = [self._tail(L, y[None]) for y in self.teacher_out[fit:]]
        return float(np.mean([gt.kl_grad(self._tail(L, (h + z @ D.T)[None]), t, head, False)[0]
                              for (z, h), t in zip(held, self.final)]))


class LSBox(DownLS, sb.Sandbox):
    pass


class MetricLSBox(DownLS, mt.MetricBox):
    pass


def pick(metric, ls_down, dose):
    cls = {(False, False): sb.Sandbox, (True, False): mt.MetricBox, (False, True): LSBox,
           (True, True): MetricLSBox}[metric, ls_down]
    if ls_down:
        cls.dose = dose
    return cls


if __name__ == "__main__":
    A = sb.parse_args(REST)
    if A.fetch or A.selftest:
        raise SystemExit("--fetch and --selftest belong to sandbox.py")
    if (OWN.metric or OWN.ls_down) and (A.train != "comp" or A.load_recon):
        raise SystemExit("--metric and --ls-down want --train comp and no --load-recon")
    if OWN.ls_down and A.holdout < 1:
        raise SystemExit("--ls-down chooses its ridge on held-out windows: --holdout 1 at least")
    sb.Sandbox = pick(OWN.metric, OWN.ls_down, OWN.dose)
    sb.run(A)
