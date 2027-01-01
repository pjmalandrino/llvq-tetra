"""pre-seal checks on NOISE quadruplets (never panels), FIT windows, anchor A."""
from curv import *
st = sys.argv[1]; load_anchor("A"); X = torch.from_numpy(lot("FIT")).to(DEV); NQ = [p for p in PAN["panels"] if p["menu"] == "NOISE"]; ref = np.load(IT / "noise-A.npz")["kl"]
def tm(p): return dict.fromkeys(p["alloc"]["ab"], 0) | {p["q"][x]: 1 for x in "abcd"}
if st == "gate1":
    c = clean_pass(X[:4]); torch.mps.synchronize()
    for i, p in enumerate(NQ):
        for path in "wo":
            t0 = time.perf_counter(); k = corners(c, p["q"], tm(p), path); say(p["id"], path, "corner KL gap to yesterday's per-window values", np.abs(k[:, :, 0] - ref[i][:, :4]).max(), f"{time.perf_counter() - t0:.1f}s")
            Cw = k[0, :, 0] - k[1, :, 0] - k[2, :, 0] + k[3, :, 0]; dr = intact_dirs(c, p["q"], path); A0 = np.mean(a0(c, dr))
            for nq, h in ((2, .1), (2, .05), (2, .2), (3, .1)):
                t0 = time.perf_counter(); o = nodes(c, p["q"], tm(p), path, dr, nq, h); m = np.tensordot(wq(nq), o, 1); t1 = time.perf_counter()
                gap = m[:, 0] + m[:, 1] - Cw
                say(p["id"], path, f"nq {nq} h {h}: C {Cw.mean():+.6f} GN+NL {m[:, :2].sum(1).mean():+.6f} (GN {m[:, 0].mean():+.6f} NL {m[:, 1].mean():+.6f} A1 {m[:, 2].mean():+.6f} A1b {m[:, 3].mean():+.6f} A0 {A0:+.6f}) window gaps", gap.round(6).tolist(), f"{t1 - t0:.1f}s", "nodes GN", o[:, :, 0].mean(1).round(5).tolist(), "NL", o[:, :, 1].mean(1).round(5).tolist())
            empty()
    say("peak GB", torch.mps.driver_allocated_memory() / 2 ** 30)
