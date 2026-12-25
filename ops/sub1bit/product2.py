"""`lr2`: the product What = A B^T of `lr`, with the order of coding, the metric of B and the two word widths free.

    lr2:<bpw>:<order>:<armB>:<bitsB>:<armA>:<bitsA>[:rf]

    <bpw>      cap on ALL the bits of the matrix (codes, padding, row scales, constants) over n m. `lr` caps the
               code alone and before padding, so the same number is not the same budget. The rank is the largest
               multiple of 24 under the cap.
    <order>    AB: A coded first, B^T refitted by least squares on the coded A, then coded.
               BA: B^T first, then A refitted and coded, as `lr` does.
    <arm>      a matquant arm, <bits> the bits of its word (48 for tetra, gain bit included; 14 + 3k for tetrak<k>)
    rf         error feedback along the rank. An error E_B of B^T costs tr(M E_B H E_B^T), M = A^T A, where `lr`
               codes the rows of B^T as if M were diagonal. B^T is coded 24 rows at a time; after each slice the rows
               not yet coded move by -M_rr^-1 M_rc E_c, the least-squares answer to the error already made. Each
               slice is one matquant call with its own constant, and that constant is billed (16 bits a slice).

The first factor's error is partly absorbed by the refit of the second, the last one's is not: (1 - r/n) c_A + c_B
for AB, (1 - r/m) c_B + c_A for BA. Handed the sandbox module by its parse_compressor, so that nothing is imported twice.
"""
import factor_duel as fd
import numpy as np

SLICE = fd.BLOCK


def total_bits(n, m, r, armB, bitsB, armA, bitsA, rf):
    """What the sidecars will add up to; asserted against them after the coding."""
    mp = m + -m % fd.BLOCK
    const = lambda arm: 16 * (1 if arm.startswith("tetrak") else 2)
    return (r * mp * bitsB // fd.BLOCK + 16 * r + (r // SLICE if rf else 1) * const(armB)
            + n * r * bitsA // fd.BLOCK + 16 * n + const(armA))


def rank_for(bpw, n, m, *fmt):
    ranks = [r for r in range(fd.BLOCK, min(n, m) + 1, fd.BLOCK) if total_bits(n, m, r, *fmt) <= bpw * n * m]
    if not ranks:
        raise SystemExit(f"lr2: no rank fits {bpw} b/w on {n}x{m}")
    return ranks[-1]


def sym(G):
    return (G + G.T) / 2


def c_lr2(sb, bpw, order, armB, bitsB, armA, bitsA, rf):
    fmt = (armB, bitsB, armA, bitsA, rf)

    def one(stage, n):
        mat, Hd = stage.mat(n), stage.ctx.Hd
        r = rank_for(bpw, mat.n, mat.m, *fmt)
        sides = []

        def code(arm, tag, X, G):
            got, side = stage.matquant(arm, {f"{n}.{tag}": (X, G)})[f"{n}.{tag}"]
            sides.append(sb.mq_bits(side))
            return got[:, : X.shape[1]].astype(np.float64)

        def code_B(BT, M):
            def rows(X, tag):
                Xp, Hp = sb.pad_input(X, stage.H)
                return code(armB, tag, Xp, Hp)[:, : mat.m]
            if not rf:
                return rows(BT, "B")
            Bq, E = np.empty_like(BT), np.empty_like(BT)
            for g in range(0, r, SLICE):
                e, X = g + SLICE, BT[g:g + SLICE]
                if g:
                    X = X - fd.spd_solve(M[g:, g:], M[g:, :g] @ E[:g])[:SLICE]
                Bq[g:e] = rows(X, f"B{g}")
                E[g:e] = Bq[g:e] - BT[g:e]
            return Bq

        A, BT = mat.balanced(r)
        R = fd.random_orthogonal(r, fd.rng_for(stage.seed, n, "lr2"))
        A, BT = A @ R, R.T @ BT
        if order == "AB":
            Aq = code(armA, "A", A, sym(BT @ (Hd @ BT.T)))
            M = sym(Aq.T @ Aq)
            Bq = code_B(fd.spd_solve(M, Aq.T @ mat.W), M)
            Gz, C = sym(Bq @ (Hd @ Bq.T)), mat.WH @ Bq.T
        else:
            Bq = code_B(BT, sym(A.T @ A))
            Gz, C = sym(Bq @ (Hd @ Bq.T)), mat.WH @ Bq.T
            Aq = code(armA, "A", fd.spd_solve(Gz, C.T).T, Gz)
        s = sb.refit_rows(C, Aq, Gz)   # folds into the row scale of A
        bits = {k: sum(b[k] for b in sides) for k in sides[0]}
        bits["coded_weights"] = mat.n * mat.m
        want = total_bits(mat.n, mat.m, r, *fmt)
        assert bits["total"] == want <= bpw * mat.n * mat.m, (n, bits, want)
        return (s[:, None] * Aq) @ Bq, bits, {"rank": r, "padded_cols": -mat.m % fd.BLOCK}

    return lambda stage, names: {n: one(stage, n) for n in names}


def parse(sb, s):
    """The compressor of `lr2:...`; ValueError on anything else, which parse_compressor turns into its refusal."""
    f = s.split(":")
    rf = f[-1] == "rf"
    _, bpw, order, armB, bitsB, armA, bitsA = f[: len(f) - rf]
    for arm, bits in ((armB, bitsB), (armA, bitsA)):
        want = 48 if arm == "tetra" else 14 + 3 * int(arm.removeprefix("tetrak"))
        if int(bits) != want:
            raise ValueError(f"{arm} has {want} bits")
    if order not in ("AB", "BA"):
        raise ValueError(order)
    return c_lr2(sb, float(bpw), order, armB, int(bitsB), armA, int(bitsA), rf)
