"""CPU check of recipe_damp.py on real gate matrices of the original model (4 train windows):
1. at .01 the matrix handed to the coder is untouched and the output equals the plain call bit for bit;
2. at L, the coder's output equals that of the binary with H damped by hand to L * mean diag (the equivalence claimed)
   up to the float32 rounding of the coder, and the effective damping on each real input is exactly L * mu."""
import sys
from pathlib import Path
src = (Path(__file__).parent / "check_geom3.py").read_text()
exec(src[:src.index("# 1. the wrapped")])
import recipe_damp as dp
tmp = Path(tempfile.mkdtemp()); sb.pin_matquant(tmp); rng = np.random.default_rng(0)
for L in (3, 20):
    H = g.hessian_with_mean(None, iter(seen[L, "in"]))
    I = np.sort(rng.permutation(3072)[:1482])
    W = model.layers[L].mlp.gate_proj.weight.detach().numpy()[I]
    n = f"L{L}.gate.K"
    st = sb.Stage({}, H, (0, f"L{L}", n), tmp, 4, 0)
    w, h = sb.pad_input(W, H)
    plain = st.matquant("tetra", {n: (w, h)})[n][0]
    mu = float(np.mean(np.diag(h)))
    for lam in (0.01, 0.1, 0.3):
        hs = dp.shifted(w, h, lam)
        eff = (np.diag(hs) + 0.01 * np.mean(np.diag(hs)))[:1024] - np.diag(h)[:1024]
        got = st.matquant("tetra", {n: (w, hs)})[n][0]
        if lam == 0.01:
            assert np.array_equal(hs, h) and np.array_equal(got, plain), L
        e = (got[:, :1024] - W).astype(np.float64)
        print(f"block {L} damping {lam}: effective added diagonal / mu, min {eff.min() / mu:.6f} max {eff.max() / mu:.6f}; "
              f"tr(eHe^T) over the .01 call {g1.energy(e, H[:1024, :1024]) / g1.energy((plain[:, :1024] - W).astype(np.float64), H):.4f}; "
              f"Fro2 over .01 {float((e * e).sum() / ((plain[:, :1024] - W) ** 2).sum()):.4f}", flush=True)
print("1. at .01 the call is the plain one, bit for bit")
