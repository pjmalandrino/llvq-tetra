# KL(served || variant) of the next-token distributions, row by row, from two `inkrun --score-from --logits-out`
# files of the same text (f32 rows of the unpadded vocabulary). usage: kl.py <served.f32> <variant.f32>
import sys
import numpy as np

V = 200058
p = np.fromfile(sys.argv[1], dtype=np.float32).reshape(-1, V).astype(np.float64)
q = np.fromfile(sys.argv[2], dtype=np.float32).reshape(-1, V).astype(np.float64)
assert p.shape == q.shape, (p.shape, q.shape)
lp = p - p.max(1, keepdims=True)
lp -= np.log(np.exp(lp).sum(1, keepdims=True))
lq = q - q.max(1, keepdims=True)
lq -= np.log(np.exp(lq).sum(1, keepdims=True))
kl = (np.exp(lp) * (lp - lq)).sum(1)
top = (p.argmax(1) == q.argmax(1)).mean()
print(f"rows {len(kl)}: KL mean {kl.mean():.6f} nats, median {np.median(kl):.6f}, p95 {np.quantile(kl, 0.95):.6f}, "
      f"max {kl.max():.6f}; top-1 agreement {top:.4f}")
