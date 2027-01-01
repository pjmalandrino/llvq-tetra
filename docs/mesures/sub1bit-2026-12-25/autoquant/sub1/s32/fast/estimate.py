"""Time of the S1 pass from the clocks of the quiet blocks, as two shared resources: the coder (CPU) and the GPU. usage: estimate.py"""
NB, SPAN = 28, 6054
# measured, attention blocks 14 and 15 alone on the machine (box_attn.log, split_logs.txt), seconds a block, by level where it applies
Q, K, V, O = (3.3, 4.6, 6.4), (1.7, 2.3, 3.2), (1.7, 2.2, 2.8, 3.3), (3.0, 4.1, 5.3, 6.3); METRIC, START, HESS, REFIT, TAIL, END = 25., 3.7, 1.6, 3.7, 4.5, 26.2
KL = (END - TAIL) / 8                                       # the last gap holds one tail and the reading of 7 cells and of the original
RATE = sum(V + O) / (sum((360, 480, 600, 720)) * 1024 * 3 / 1e6)   # coder seconds a million weights at 4 threads; the MLP is scaled by its weights
MLPW = 3 * sum((1128, 1464, 1848, 2280)) * 1024 / 1e6
# ASSUMED split of the torch phases into GPU work and CPU algebra (64-bit sums, eigh, random numbers): no stored clock separates them
G = dict(metric=12., refit=1.7, solve=3.2, start=3.7, mlp_start=5., hess_o=1.5, hess_d=1.7); ATT = 1.1     # ATT: the attention of 128 windows
t = {}
t["old"] = (NB * (sum(Q + K + V + O) + RATE * MLPW), NB * (G["metric"] + G["start"] + 4 * G["hess_o"] + 7 * G["refit"] + 7 * TAIL + 8 * KL), NB * (G["mlp_start"] + 4 * (G["hess_d"] + G["solve"]) + 4 * TAIL + 5 * KL))
def new(threads=10, n=16, q=2, eff=.9):
    w = n / 16; c = NB * (sum(Q[:q] + K[:q] + V + O) + RATE * MLPW) * 4 / threads / eff
    return c, NB * (G["metric"] + G["start"] + 4 * (G["hess_o"] - ATT) + (4 + q) * (G["refit"] + w * TAIL) + (5 + q) * KL * w), NB * (G["mlp_start"] + ATT + 4 * (G["solve"] - ATT) + 4 * w * TAIL + 5 * KL * w)
t["new, 10 threads, the 308 cells"] = new(q=3); t["  and q+k top on demand"] = new(); t["  and 8 price windows"] = new(n=8)
print(f"coder {RATE:.2f} s a million weights at 4 threads; KL reading {KL:.2f} s for 16 windows of one cell"); hi = SPAN / max(t["old"][0], t["old"][1] + t["old"][2])
print(f"{'estimated seconds':36s}{'coder':>7s}{'GPU attn':>9s}{'GPU mlp':>9s}{'GPU':>7s}{'span: 1.15 to ' + format(hi, '.2f') + ' x the busier one':>42s}")
for n, (c, a, m) in t.items(): f = max(c, a + m); print(f"{n:36s}{c:7.0f}{a:9.0f}{m:9.0f}{a + m:7.0f}{1.15 * f:26.0f} to {hi * f:5.0f}")
