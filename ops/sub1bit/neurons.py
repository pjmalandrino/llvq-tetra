#!/usr/bin/env python3
"""metric_ls.py with one more container for gate, up and down: a low-rank product for most hidden neurons, and whole neurons
(a row of gate, a row of up, a column of down) coded directly with the 48-bit Tetra word. Exploratory.

    neurons.py [switches of metric_ls.py] <any option of sandbox.py, --train comp>
    spec:  lrn:<bpw>:<rank>[:<arm>:<bits>]     on gate, up and down; rank 0 drops the other neurons; the arm codes the kept ones

Which neurons: just before gate and up are coded, the energy each neuron adds to the block output on the student stream,
weighted as the loss the stage trains
(|d_i|^2 mean (h_i / |y|)^2 on positions 1 onward, plus the --firsts term); the k largest. How many: the largest multiple of 24 whose exact total over the three
matrices stays under that of the pure product `lr:<bpw>:mq:tetrak10:44`, 12 bits an index included (billed on down).
gate, up:  kept rows coded under H, the product fitted on the other rows. No interaction: rows share no error under H.
down:      the product is fitted on the other columns under the Schur complement of H, since the kept columns can absorb what it
           misses; the kept columns are then re-solved given the coded product, and coded under their own block of H.
Row scales fold: a trained row scale of gate or up lands on one container only, one of down on both.
"""
import os
import sys

if __name__ == "__main__":
    import metric_ls as ml
    OWN, REST = ml.parse_own(sys.argv[1:])
    os.environ["HF_HUB_OFFLINE"] = "1"
else:
    import metric_ls as ml
import numpy as np  # noqa: E402
import torch  # noqa: E402

sb, fd = ml.sb, ml.sb.fd
LOW, BL = "tetrak10", 44
SET = {}              # {"I": kept neurons, "J": the others}, of the block being coded
up24 = lambda n: -(-n // fd.BLOCK)


def bits(t, n, m, r, k, BK):
    """Exact bits of one matrix, as the sidecars add up: codes with padding, one f16 scale a row of each coded piece, constants."""
    if t == "down":
        low = (r * up24(m - k) + n * up24(r)) * BL + 16 * (r + n) * (r > 0)
        kept = (n * up24(k) * BK + 16 * n + 12 * k) if k else 0
    else:
        low = (r * up24(m) + (n - k) * up24(r)) * BL + 16 * (r + n - k) * (r > 0)
        kept = k * up24(m) * BK + 16 * k
    return low + kept


def count(bpw, r, hidden, width, BK):
    full = sb.budget_rank(bpw, BL / fd.BLOCK, hidden, width, fd.BLOCK)
    tot = lambda q, k: 2 * bits("up", hidden, width, q, k, BK) + bits("down", width, hidden, q, k, BK)
    k = 0
    while tot(r, k + fd.BLOCK) <= tot(full, 0):
        k += fd.BLOCK
    return k


def c_lrn(bpw, r, KEEP, BK):
    def one(stage, name):
        t, W = name.split(".")[1], np.asarray(stage.items[name], dtype=np.float64)
        I, J, H, Hd, (n, m) = SET["I"], SET["J"], stage.H, stage.ctx.Hd, W.shape
        sides, out = [], np.empty_like(W)

        def code(arm, tag, X, G):
            got, side = stage.matquant(arm, {f"{name}.{tag}": sb.pad_input(X, G)})[f"{name}.{tag}"]
            sides.append(sb.mq_bits(side))
            return got[:, : X.shape[1]].astype(np.float64)

        def product(X, G, Gd):
            if not r:
                return np.zeros_like(X)
            C = np.linalg.cholesky(Gd)
            P, s, _ = np.linalg.svd(X @ C, full_matrices=False)
            B = fd.random_orthogonal(r, fd.rng_for(stage.seed, name, "lrn")).T @ ((P[:, :r].T @ X) / np.sqrt(s[:r])[:, None])
            Bq = code(LOW, "B", B, G)
            HB = Gd @ Bq.T
            Gz, C = Bq @ HB, X @ HB
            Gz = (Gz + Gz.T) / 2
            Aq = code(LOW, "A", fd.spd_solve(Gz, C.T).T, Gz)
            return (sb.refit_rows(C, Aq, Gz)[:, None] * Aq) @ Bq

        if t == "down":
            K = np.linalg.solve(Hd[np.ix_(I, I)], Hd[np.ix_(I, J)])
            S = Hd[np.ix_(J, J)] - Hd[np.ix_(J, I)] @ K
            S = (S + S.T) / 2
            out[:, J] = product(W[:, J], S, S)
            out[:, I] = code(KEEP, "K", W[:, I] + (W[:, J] - out[:, J]) @ K.T, H[np.ix_(I, I)])
        else:
            out[J] = product(W[J], H, Hd)
            out[I] = code(KEEP, "K", W[I], H)
        b = {k: sum(x[k] for x in sides) for k in sides[0]}
        b["coded_weights"] = n * m
        b["tail"] += 12 * len(I) * (t == "down")
        b["total"] += 12 * len(I) * (t == "down")
        want = bits(t, n, m, r, len(I), BK) + b["centroids"]
        assert b["total"] == want, (name, b, want)
        return out, b, {"rank": r, "kept_neurons": len(I)}

    def run(stage, names):
        return {n: one(stage, n) for n in names}
    run.rank, run.count = r, lambda *shape: count(bpw, r, *shape, BK)
    return run


_parse = sb.parse_compressor


def parse_compressor(s):
    if s.startswith("lrn:"):
        f = s.split(":")
        arm, b = (f[3], int(f[4])) if len(f) == 5 else ("tetra", 48)
        return c_lrn(float(f[1]), int(f[2]), arm, b)
    return _parse(s)


sb.parse_compressor = parse_compressor


class Pick:
    """Mixin: chooses the neurons of the block just before gate and up are coded."""

    def _compress(self, L, mods, stage_types, H):
        if tuple(stage_types) == ("gate", "up"):
            f = self.fn[self.by_block.get(L, self.spec)["up"]]
            if hasattr(f, "rank"):
                block, e = self.model.layers[L], 0.0
                for i, h in enumerate(self._inputs_of(block, mods["down"])):
                    e = e + (h[0, 1:].square() / self.teacher_out[i, 1:].square().sum(-1, keepdim=True)).mean(0) / len(self.student)
                x = self.firsts
                if x:      # the stage's own loss has this second term: the neurons only the first position uses count too
                    z = self._pairs(block, mods["down"], x["xs"], self.pe1, x["yt"])[0][: x["fit"], 0]
                    e = e + self.train.firsts_weight * z.square().sum(0) / x["yt"][: x["fit"]].square().sum()
                e = (e * mods["down"].weight.detach().square().sum(0)).cpu().double().numpy()
                k = f.count(*mods["up"].weight.shape)
                o = np.argsort(-e, kind="stable")
                SET["I"], SET["J"] = np.sort(o[:k]), np.sort(o[k:])
                self.log(f"block {L}: {k} neurons kept, {e[o[:k]].sum() / e.sum():.3f} of the output energy")
        return super()._compress(L, mods, stage_types, H)


if __name__ == "__main__":
    A = sb.parse_args(REST)
    if A.train != "comp" or A.load_recon:
        raise SystemExit("neurons.py wants --train comp and no --load-recon")
    base = ml.pick(OWN.metric, OWN.ls_down, OWN.dose)
    sb.Sandbox = type("NeuronBox", (Pick, base), {})
    sb.run(A)
