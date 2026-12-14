"""The attention kernels of `inkrun --rows-ab --kernel-times on`, quad (on) over today's int8 kernels (off).

The job's own reading printed `{}`: it read a `kernel_times` key that the JSON does not have. The census is in
`contexts[0].census[arm].kernels` (seconds and launches by kernel name). Standard library only.
Usage: python3 census-ratios.py <this directory>
"""
import json
import sys

d = sys.argv[1] if len(sys.argv) > 1 else "."
C = {q: json.load(open(f"{d}/inkrun-rows-{q}.json"))["contexts"][0]["census"] for q in ("off", "on")}
PAIRS = {
    "rows": [("products", "attn-dense-products-rows-q8w", "attn-dense-products-rows-q8q"),
             ("out", "attn-dense-out-rows-q8w", "attn-dense-out-rows-q8q")],
    "one": [("products", "attn-dense-products-q8", "attn-dense-products-q8q"),
            ("out", "attn-dense-out-q8", "attn-dense-out-q8q")],
}


def per_launch(arm, q, name):
    k = {x["kernel"]: x for x in C[q][arm]["kernels"]}[name]
    return k["seconds"] / k["launches"] * 1e6, k["launches"]


print("arm   kernel    off us/launch  on us/launch  on/off   launches off/on")
for arm in ("w1", "w2", "w4", "w8", "dseq"):
    for label, off, on in PAIRS["one" if arm == "dseq" else "rows"]:
        a, la = per_launch(arm, "off", off)
        b, lb = per_launch(arm, "on", on)
        print(f"{arm:5} {label:9} {a:13.2f} {b:13.2f}  x{b / a:.3f}  {la}/{lb}")
for arm in ("w1", "w2", "w4", "w8", "dseq"):
    s = {q: sum(x["seconds"] for x in C[q][arm]["kernels"]) for q in ("off", "on")}
    n = {q: C[q][arm]["counted_launches"] for q in ("off", "on")}
    print(f"{arm:5} all kernels: off {s['off'] * 1e3:.2f} ms, on {s['on'] * 1e3:.2f} ms, x{s['on'] / s['off']:.3f}; launches {n['off']}/{n['on']}")
