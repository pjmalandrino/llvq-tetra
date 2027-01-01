"""Size against coherence. Per-sample rms and mean over samples of FIXED and DIRECT, by error type and eps. Then the parity test for sign-symmetric noise."""
from sweep import *
r = lambda v: float(np.sqrt(np.mean(np.square(np.asarray(v)))))
print("pair (4, 8), N 16, D 64, 512 samples, 24 nets, clean context. rms_x: over samples and nets. m: mean over samples, rms over nets. coh = m / rms_x. s: mean over nets of the sign of m")
print(f"{'kind':8}{'eps':>5}{'ctx':>4} |{'rmsF':>9}{'rmsD':>9}{'D/F size':>9} |{'mF':>9}{'mD':>9}{'D/F mean':>9} |{'cohF':>6}{'cohD':>6}{'sF':>6}{'sD':>6}{'D>F':>6}")
for ctx in (0., 1.):
    for kind in ("noise", "sign", "mask", "lowrank", "shrink"):
        for eps in (.1, .3, 1.):
            A = []
            for sd in range(24):
                n = Net(64, 16, sd, S=512); n.errors(kind, eps); o = split(n, *gates(16, 4, 8, ctx=ctx)); A.append([r(o["F"]), r(o["D"]), float(o["F"].mean()), float(o["D"].mean())])
            a = np.array(A); p = [r(a[:, i]) for i in range(4)]
            print(f"{kind:8}{eps:5}{int(ctx):4} |{p[0]:9.1e}{p[1]:9.1e}{p[1] / p[0]:9.2f} |{p[2]:9.1e}{p[3]:9.1e}{p[3] / p[2]:9.2f} |{p[2] / p[0]:6.2f}{p[3] / p[1]:6.2f}{np.sign(a[:, 2]).mean():+6.2f}{np.sign(a[:, 3]).mean():+6.2f}{(abs(a[:, 3]) > abs(a[:, 2])).mean():6.2f}", flush=True)
print("\nparity, noise, pair (4, 8), clean context: each gated error drawn, then the 4 sign flips averaged (even part). rms over 24 nets of the sample mean")
E_ = [.03, .1, .3, 1.]; T = []
for eps in E_:
    A = []
    for sd in range(24):
        n = Net(64, 16, sd, S=128); n.errors("noise", eps); B = list(n.B); v = []
        for a in (1, -1):
            for b in (1, -1): n.B[4], n.B[8] = a * B[4], b * B[8]; o = split(n, *gates(16, 4, 8)); v.append([float(o[k].mean()) for k in ("F", "D", "GN")])
        v = np.array(v); A.append(np.concatenate([v[0], v.mean(0)]))
    T.append([r(np.array(A)[:, i]) for i in range(6)]); print(eps, "one draw F, D, GN: %.1e %.1e %.1e | even part F, D, GN: %.1e %.1e %.1e" % tuple(T[-1]), flush=True)
T = np.log10(np.array(T)); print("slope in eps between .03 and .3:", np.round((T[2] - T[0]) / 1., 2), "(one draw F, D, GN; even F, D, GN)")
