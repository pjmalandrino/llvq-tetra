import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from alloc_study import *
def ratio(w): r = np.nanmean(k[:, :, w], 2); return r / r[:, 1:2] * S0[:, 1:2]
top = np.zeros((84, 4), bool); top[kind == 0, 2] = True
def noq(S):                                        # q+k top level read on the log-log line of the two others, except where the table needs it (block 0)
    S = S.copy(); i = np.flatnonzero(kind == 0)[1:]; f = (np.log(b[i, 2]) - np.log(b[i, 0])) / (np.log(b[i, 1]) - np.log(b[i, 0])); S[i, 2] = S[i, 0] * (S[i, 1] / S[i, 0]) ** f; return S
x = np.array([np.corrcoef(k[i, 1], k[i, j])[0, 1] for i in range(84) for j in range(4) if ok[i, j] and j != 1]); print(f"correlation over windows of a level with the hand level: median {np.median(x):.3f}, least {x.min():.3f}")
rng = np.random.default_rng(1)
for m in (8, 6, 4, 2, 1):
    W = [rng.choice(16, m, replace=False) for _ in range(40)]; n = 84 * 16 + 224 * m; n2 = 84 * 16 + 197 * m; e = np.concatenate([np.abs(ratio(w) / S0 - 1)[ok & (np.arange(4) != 1)] for w in W])
    report(f"hand on 16, others on {m} by ratio; {n / 4928:.0%} of reads; error median {np.median(e):.1%} 95 % {np.percentile(e, 95):.1%}", [tables(ratio(w)) for w in W])
    report(f"   and q+k top on demand; {n2 / 4928:.0%} of the reads", [tables(noq(ratio(w))) for w in W])
report("the rule itself: others on windows 0 to 3", [tables(noq(ratio(np.arange(4))))]); report("the rule itself: others on windows 0 to 7", [tables(noq(ratio(np.arange(8))))])
