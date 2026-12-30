"""AFTER the pilot, from the clocks on disk only: raw times of each arm by category and budget"""
import json
L = json.load(open("d/ledger0.json")); s = lambda k: L[k]["seconds"]; p1, p1g, p2, p3 = s("S1_singles_T_and_round"), s("S1_singles_gptq"), s("S2_gradient"), s("S3_fit") + s("S3_pass"); N = "not recorded"
print("| category, budget | writer | S1 pricing | S2 pricing | S3 fit + pass | solve, S1 + S2 + S3 together | own solve of S1, S2 or S3 |\n|---|---|---|---|---|---|---|")
for c in ("free", "prod"):
    for b in ("low", "mid", "high"):
        for w in "rg": print(f"| {c} {b} | {w} | {f'{p1:.1f}' if w == 'r' else f'{p1g:.1f} for GPTQ, plus the Tetra half of {p1:.1f} ({N} apart)'} | {p2:.1f} (both writers) | {s('S3_fit'):.1f} + {s('S3_pass'):.1f} (both writers) | {s(f'solve_{c}_{b}_{w}'):.3f} | {N} |")
print("\n| category, mid, rounded | exchange stage, s | with S3 pricing, s | over S1 pricing | against the direct measure, same rule |\n|---|---|---|---|---|")
for c in ("free", "prod"):
    for u in "AB":
        for h, n in (("law", "S5"), ("measured", "S5m")): t = s(f"hybrid_{c}_{u}_{h}"); print(f"| {c} {n}{u} | {t:.1f} | {t+p3:.1f} | {(t+p3)/p1:.3f} | {'' if h == 'measured' else '%+.1f s' % (t - s(f'hybrid_{c}_{u}_measured'))} |")
