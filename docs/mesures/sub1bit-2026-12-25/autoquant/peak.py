"""peak GPU memory of one pricing method in its own process, on 4 train windows (DEV). usage: peak.py S1|S2|S3|law|direct . Written after the seal: the sealed clock read the allocator's pool, which keeps the largest earlier stage."""
import sys; m = sys.argv[1]; sys.argv = ["x", "dev", "0"]
import bench as b, threading, time; torch, np = b.torch, b.np
net = b.Net("mps"); base0 = torch.mps.driver_allocated_memory() / 1e9; O = b.load_options(0, "mps", ("r",) ); W = [{t: O["T"][l][t] for t in b.TY} for l in range(b.NL)]; X = b.lot("DEV"); pk = [0.]; live = [0.]
def w():
    while True: pk[0] = max(pk[0], torch.mps.driver_allocated_memory() / 1e9); live[0] = max(live[0], torch.mps.current_allocated_memory() / 1e9); time.sleep(.005)
threading.Thread(target=w, daemon=True).start(); w0 = torch.mps.current_allocated_memory() / 1e9
if m == "S1": b.M = 28; b.MATS = b.MATS[:28]; b.singles(net, O, X, ("T", "r"))
if m == "S2": b.slopes_anchor(net, O, X, ("r",))
if m in ("S3", "law"):
    A = b.fitmaps(net, W, X)
    if m == "S3": b.slopes_map(net, O, X, ("r",), A)
    else: b.law(net, O, "r", X, [np.zeros(b.M, int), np.ones(b.M, int)], A)
if m == "direct": b.measure(net, X, [W])
b.sync(); time.sleep(.05); print(f"{m}: weights and options held {w0:.1f} GB, peak live tensors {live[0]:.1f} GB, peak pool {pk[0]:.1f} GB", b.date())
