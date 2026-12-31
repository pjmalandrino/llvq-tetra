"""Is R_k the true slope? The group's own error is removed by a fraction t at its output in the assembled HAND, on 4 price windows. Only read, never a price."""
import sys; sys.argv = ["rl.py", "none"]
exec(open(__import__("pathlib").Path(__file__).with_name("rl.py")).read())
hm = load(); sk.load_sink(hm, HAND / "sink"); sb.load_recon(hm, HAND / "recon"); Y = emb(X[:4]); Rr = np.load(P / "R.npz")["R"]
orig = [dict(W0[L], sink_v=C[L][1] if L >= START else None) for L in range(NB)]
for L, g in ((5, "qk"), (12, "vo"), (20, "mlp"), (9, "qk")):
    b = hm.layers[L]; w = {t: orig[L][t] for t in GR[g]} | ({"sink_v": orig[L]["sink_v"]} if g == "vo" else {}); f = mlp if g == "mlp" else att; ln = b.post_attention_layernorm if g == "mlp" else b.input_layernorm; mod = b.mlp if g == "mlp" else b.self_attn; k = {}
    for t in (0., .05, -.05, .5, 1.):
        got = {}; h1 = ln.register_forward_pre_hook(lambda _m, a: got.setdefault("h", a[0]))
        def out(_m, _a, o, t=t, busy=[]):
            if busy: return
            busy.append(1); y = o if g == "mlp" else o[0]
            with Put(b, w): y0 = f(b, got["h"])
            busy.clear(); got.clear(); z = y - t * (y - y0); return z if g == "mlp" else (z, *o[1:])
        h2 = mod.register_forward_hook(out); k[t] = kl_read(REF[:4], {"x": finals_of(hm, pe, Y, 0)}, head)["x"].mean(); h1.remove(); h2.remove()
    say("block", L, g, "R on these 4 windows", Rr[L, KINDS.index(g), :4].mean(), "slope by differences", (k[-.05] - k[.05]) / .1, "fall at t = .5", k[0.] - k[.5], "fall at t = 1", k[0.] - k[1.])
