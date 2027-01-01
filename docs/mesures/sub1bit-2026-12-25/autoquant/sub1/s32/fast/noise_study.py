import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent)); from alloc_study import *
rng = np.random.default_rng(3)
for e in (.0005, .002, .005): report(f"every price moved by a random {e:.2%} (one sigma)", [tables(S0 * (1 + e * rng.standard_normal(S0.shape))) for _ in range(20)])
