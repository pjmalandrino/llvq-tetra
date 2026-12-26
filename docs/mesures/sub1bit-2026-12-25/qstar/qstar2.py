"""Best precision against the budget. Same coder, choice of neurons, refit and KL as ideas2/floor/floor.py and floor2x.py (imported, not edited).
qstar2.py <blocks>: qstar.py, trimmed for time. A block runs 1.0 b/w on train + validation windows, checks the journal's gate (3 %) and stops on a
miss, then 0.5, 1.5 and the side arms on validation only. Second call with `extra`: the widths left out.      forward passes on the GPU, coders on the CPU.
KL windows: the journal's 16 train windows (gate), then the first 16 validation windows (lines). The test split is never opened."""
import sys, time, shutil
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path.home() / "llvq-sub1bit-runs/ideas2/floor"))
import floor as fl
from floor import ca, fd, mt, ch, sb, np, torch
OUT = Path(__file__).resolve().parent; N, M = 3072, 1024
fl.SCAL.update({"s2.33": 5, "s2.67": 6}); fl.STEP.update({5: .843, 6: .7334})
_old = fl.row_bits
fl.row_bits = lambda arm, m: -(-m // 3) * {"s2.33": 7, "s2.67": 8}[arm] + 16 if arm in ("s2.33", "s2.67") else _old(arm, m)
ARMS = ["tetra", "tetrak7", "tetrak3", "s2", "s2x", "s1.6", "s1", "s2.33", "s2.67", "s3", "s4"]
FULL = ["tetra", "s1.6", "s2", "s2.33", "s3", "s4"]                  # every neuron kept: quantization alone
base = lambda arm: "s2" if arm == "s2x" else arm                      # s2x: 2-bit scalar at the largest count the cap allows


def count(arm, cap):
    return max(k for k in range(1, N + 1) if fl.total("s2", k) <= cap) if arm == "s2x" else fl.count(arm, cap)


def cap_of(b): return sum(ca.product_bits(b, *s)[1] for s in ((N, M), (N, M), (M, N)))


CORE = ["tetra", "tetrak7", "s2", "s2x", "s1.6", "s1", "s2.33", "s3"]
def plan(extra):
    J = lambda b, arms: [(f"{b}:{x}", base(x), count(x, cap_of(b)), cap_of(b)) for x in arms]
    cut = lambda b: (f"cut{count('tetra', cap_of(b))}", None, count("tetra", cap_of(b)), None)
    if extra: return [], J(.5, ["s2.67", "s4", "tetrak3"]) + J(1.5, ["s2.67", "s4"])
    return J(1., CORE), J(.5, CORE) + J(1.5, ["tetra", "tetrak7", "s2x", "s1.6", "s1", "s2.33", "s3"]) + [cut(.5), cut(1.), cut(1.5)] + [(f"full:{x}", x, N, None) for x in ("tetra", "s2", "s3")]


def gate(m, L):
    J = {r["candidate"]: r for r in ca.read_map(fl.HERE / "b1.0/map.csv") if int(r["block"]) == L}; bad = []
    for r in ca.read_map(m.out / "map.csv"):
        c = r["candidate"][4:]
        if int(r["block"]) != L or not r["candidate"].startswith("1.0:") or c not in J: continue
        assert r["kept"] == J[c]["kept"]; d = np.mean([float(x) for x in r["kl_windows"].split()][:16]) / float(J[c]["kl"]) - 1
        m.say(f"gate block {L} {c:8s} {d:+.2%} of the journal"); bad += [c] * int(abs(d) > .03)
    if bad: raise SystemExit(f"GATE FAILED block {L}: {bad}")


def go(m, blocks, extra):
    dev = m.a.device; layers = m.model.layers
    emb = lambda W: [m.model.embed_tokens(torch.from_numpy(w).to(dev)[None]) for w in W]
    S, V = emb(m.W), emb(m.V); final = [m.tail(-1, h) for h in V]
    for L in range(max(blocks) + 1):
        Ys, Yv = [m.block(L, h) for h in S], [m.block(L, h) for h in V]
        if L in blocks:
            done = {r["candidate"] for r in ca.read_map(m.out / "map.csv") if int(r["block"]) == L}
            stages = [[j for j in p if j[0] not in done] for p in plan(extra)]
            block = layers[L]
            W0 = {t: block.get_submodule(ch.PATHS[t]).weight.cpu().double().numpy() for t in ("gate", "up", "down")}
            Y, H, e = [], 0, 0
            for h, y in zip(S, Ys):
                mid = h + block.self_attn(hidden_states=block.input_layernorm(h), attention_mask=None, position_embeddings=m.pe)[0]
                x = block.post_attention_layernorm(mid)[0]; s = y[0].square().sum(-1, keepdim=True).rsqrt()
                H = H + x.T @ x / len(x); e = e + (m.last_input(block, "mlp", x, {}) * s)[1:].square().mean(0)
                Y.append((x, y[0] - mid[0], s))
            H = mt.sym(H.cpu().double() / len(S)).numpy(); e = e.cpu().double().numpy() * np.square(W0["down"]).sum(0)
            order = np.argsort(-e, kind="stable"); built = {}; m.say(f"block {L}: {[len(p) for p in stages]} splices")
            for z, jobs in enumerate(stages):
              q0 = 0 if z == 0 else 16; built = {}
              for name, x, k, cap in jobs:
                  t0 = time.perf_counter(); I = np.sort(order[:k]); J = np.setdiff1d(np.arange(N), I); new, bits = {}, 0
                  for t in ("gate", "up"):
                      new[t] = np.zeros_like(W0[t])
                      new[t][I], b = (W0[t][I], 0) if x is None else m.code(x, f"L{L}.{t}", W0[t][I], H, L)
                      bits += b
                  C, D = m.moments(L, Y, W0, new, "mlp"); Cd = fd.damped(C, fd.DAMP); G = C[np.ix_(I, I)]
                  X = D[:, I] + D[:, J] @ np.linalg.solve(Cd[np.ix_(I, I)], Cd[np.ix_(I, J)]).T if len(J) else D
                  q, b = (X, 0) if x is None else m.code(x, f"L{L}.down", X, G, L)
                  bits += b + (0 if x is None or k == N else 12 * k); new["down"] = np.zeros_like(D); new["down"][:, I] = q
                  assert x is None or (bits == fl.total(x, k) and (cap is None or bits <= cap)), (name, bits, cap)
                  built[name, "float" if x is None else "coded"] = (new, bits, {"rank": 0, "kept": k}, time.perf_counter() - t0)
                  if len(built) == 8: m.read(L, "mlp", V[q0:], Yv[q0:], final[q0:], built); built = {}
              if built: m.read(L, "mlp", V[q0:], Yv[q0:], final[q0:], built)
              if z == 0: gate(m, L)
        S, V = Ys, Yv; torch.mps.empty_cache()


if __name__ == "__main__":
    if sys.argv[1] == "counts":
        for b in (.5, 1., 1.5): print(b, cap_of(b), {x: (count(x, cap_of(b)), round(fl.total(base(x), count(x, cap_of(b))) / 9437184, 4)) for x in ARMS})
        sys.exit()
    a = ca.parse_args(["--model", "Qwen/Qwen3-0.6B-Base", "--revision", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd", "--out", str(OUT),
                       "--threads", "4", "--groups", "mlp", "--device", "mps", "--tag", "grid"])
    torch.set_num_threads(4)
    with torch.no_grad():
        m = fl.Floor(a)
        val = sb.grid(sb.split_ids(a.model, a.revision, "validation", a.cache), a.seq_len)[:16]
        m.V = np.concatenate([m.V, val]); m.say("KL windows: 16 train (journal), then validation 0 to 15")
        try: go(m, [int(x) for x in sys.argv[1].split(",")], "extra" in sys.argv)
        finally: shutil.rmtree(m.tmp, ignore_errors=True)
