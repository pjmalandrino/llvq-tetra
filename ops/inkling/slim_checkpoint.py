"""Write the text-only checkpoint of a smaller file set: the same file without the attention matrices its records carry.

    python3 ops/inkling/slim_checkpoint.py <model.safetensors> <out.safetensors> --drop wq_du,wk_dv

A file set that codes some attention matrices (`attention/*.llvqrec`, read by
`llvq-llm/src/inkling/loader.rs` `open_with_attention`) must not also hold them in its checkpoint: the loader refuses
a matrix given twice. This script copies every tensor of the text-only checkpoint except
`model.llm.layers.{L}.attn.{name}.weight` for the names of `--drop`, in the order of the source, byte for byte.

Refused: a name outside the six the loader accepts, and a name that is not in every layer of the source. Standard
library only. Nothing is uploaded.
"""

import argparse
import hashlib
import json
import os
import re
import struct
import sys

CODED_ATTENTION = ("wq_du", "wk_dv", "wv_dv", "wo_ud", "gate_attn", "wr_du")
NAME = re.compile(r"^model\.llm\.layers\.(\d+)\.attn\.(\w+)\.weight$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--drop", required=True, help="comma-separated, among " + ", ".join(CODED_ATTENTION))
    a = ap.parse_args()
    drop = a.drop.split(",")
    bad = [d for d in drop if d not in CODED_ATTENTION]
    if bad or len(set(drop)) != len(drop):
        sys.exit(f"refused: --drop {a.drop!r}; names among {', '.join(CODED_ATTENTION)}, each once")
    if os.path.exists(a.out):
        sys.exit(f"refused: {a.out} exists")

    with open(a.src, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        meta = header.pop("__metadata__", None)
        layers = {int(m.group(1)) for k in header if (m := NAME.match(k))}
        gone = {k for k in header if (m := NAME.match(k)) and m.group(2) in drop}
        for d in drop:
            have = {int(m.group(1)) for k in gone if (m := NAME.match(k)) and m.group(2) == d}
            if have != layers or not layers:
                sys.exit(f"refused: {d} is in {len(have)} of the {len(layers)} layers of {a.src}")
        kept = sorted((k for k in header if k not in gone), key=lambda k: header[k]["data_offsets"][0])
        out_header, at = {}, 0
        for k in kept:
            b, e = header[k]["data_offsets"]
            out_header[k] = {"dtype": header[k]["dtype"], "shape": header[k]["shape"], "data_offsets": [at, at + e - b]}
            at += e - b
        if meta is not None:
            out_header = {"__metadata__": meta, **out_header}
        text = json.dumps(out_header, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 8)
        tmp = a.out + ".tmp"
        h = hashlib.sha256()
        with open(tmp, "wb") as o:
            for piece in (struct.pack("<Q", len(text)), text):
                o.write(piece)
                h.update(piece)
            for k in kept:
                b, e = header[k]["data_offsets"]
                f.seek(base + b)
                left = e - b
                while left:
                    buf = f.read(min(left, 1 << 22))
                    if not buf:
                        sys.exit(f"refused: {a.src} ends inside {k}")
                    o.write(buf)
                    h.update(buf)
                    left -= len(buf)
        os.rename(tmp, a.out)
    dropped = sum(header[k]["data_offsets"][1] - header[k]["data_offsets"][0] for k in gone)
    print(f"{a.out}: {len(kept)} tensors kept, {len(gone)} dropped ({dropped} bytes), "
          f"{os.path.getsize(a.out)} bytes, sha256 {h.hexdigest()}")


if __name__ == "__main__":
    main()
