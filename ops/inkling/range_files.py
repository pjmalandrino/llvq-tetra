"""Write the safetensors files of the larger sizes of Inkling 2 Mini (LLVQ_M to LLVQ_XXL), byte for byte from the
native checkpoint, and check them.

    python3 ops/inkling/range_files.py native <native.safetensors> <repo>/native 0 1 ... 19
    python3 ops/inkling/range_files.py tables <repo>/model.safetensors <native.safetensors> <repo>/LLVQ_XXL/model.safetensors
    python3 ops/inkling/range_files.py check <file> <source.safetensors>...

`native` writes `L{LL}.safetensors` for each layer named: every tensor `model.llm.layers.{L}.mlp.experts.*` of the
native file (the codes, their scales, `amax` and the denominator for the NVFP4 layers), in the order of the source,
and nothing else. The engine reads it through `llvq-llm/src/inkling/expert_files.rs` `NativeLayer`, which refuses
any other tensor.

`tables` writes the checkpoint of LLVQ_XXL: every tensor of the text-only checkpoint, then `model.llm.embed.weight`
and `model.llm.unembed.weight` of the native file in BF16, as it ships them. Without the int4 tables, the engine
reads the embedding rows and the output head from this file.

`check` reads every tensor of `<file>` and compares its dtype, its shape and its bytes with the tensor of the same
name in the first source that holds it; a tensor no source holds is a failure. It prints the counts.

Standard library only. A file that exists is refused. Nothing is uploaded.
"""

import hashlib
import json
import os
import re
import struct
import sys

EXPERTS = re.compile(r"^model\.llm\.layers\.(\d+)\.mlp\.experts\.")
TABLES = ("model.llm.embed.weight", "model.llm.unembed.weight")
CHUNK = 1 << 22


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    meta = h.pop("__metadata__", None)
    return h, meta, 8 + n


def write(out, parts, meta):
    """`parts`: (name, dtype, shape, source path, absolute offset, length), in file order."""
    if os.path.exists(out):
        sys.exit(f"refused: {out} exists")
    hdr, at = {}, 0
    for name, dtype, shape, _, _, n in parts:
        if name in hdr:
            sys.exit(f"refused: {name} twice")
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + n]}
        at += n
    if meta is not None:
        hdr = {"__metadata__": meta, **hdr}
    text = json.dumps(hdr, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".tmp"
    h = hashlib.sha256()
    files = {}
    with open(tmp, "wb") as o:
        for piece in (struct.pack("<Q", len(text)), text):
            o.write(piece)
            h.update(piece)
        for name, _, _, src, off, n in parts:
            f = files.get(src) or files.setdefault(src, open(src, "rb"))
            f.seek(off)
            left = n
            while left:
                buf = f.read(min(left, CHUNK))
                if not buf:
                    sys.exit(f"refused: {src} ends inside {name}")
                o.write(buf)
                h.update(buf)
                left -= len(buf)
    for f in files.values():
        f.close()
    os.rename(tmp, out)
    print(f"{out}: {len(parts)} tensors, {os.path.getsize(out)} bytes, sha256 {h.hexdigest()}")


def tensors(path, keep):
    h, meta, base = header(path)
    names = sorted((k for k in h if keep(k)), key=lambda k: h[k]["data_offsets"][0])
    return [(k, h[k]["dtype"], h[k]["shape"], path, base + h[k]["data_offsets"][0],
             h[k]["data_offsets"][1] - h[k]["data_offsets"][0]) for k in names], meta


def cmd_native(src, out_dir, layers):
    for L in layers:
        parts, meta = tensors(src, lambda k, L=L: (m := EXPERTS.match(k)) is not None and int(m.group(1)) == L)
        if not parts:
            sys.exit(f"refused: layer {L} has no expert tensor in {src}")
        write(os.path.join(out_dir, f"L{L:02d}.safetensors"), parts, meta)


def cmd_tables(slim, native, out):
    parts, meta = tensors(slim, lambda k: True)
    if any(p[0] in TABLES or EXPERTS.match(p[0]) for p in parts):
        sys.exit(f"refused: {slim} already holds a table or an expert tensor")
    extra, _ = tensors(native, lambda k: k in TABLES)
    if sorted(p[0] for p in extra) != sorted(TABLES) or any(p[1] != "BF16" for p in extra):
        sys.exit(f"refused: {native} does not hold the two BF16 tables")
    write(out, parts + sorted(extra, key=lambda p: TABLES.index(p[0])), meta)


def cmd_check(path, sources):
    h, _, base = header(path)
    srcs = [(s, *header(s)) for s in sources]
    handles = {}
    n = nbytes = 0
    for name, v in sorted(h.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        hit = next(((s, sh[name], sb) for s, sh, _, sb in srcs if name in sh), None)
        if hit is None:
            sys.exit(f"FAIL: {name} is in no source")
        s, sv, sb = hit
        if (sv["dtype"], sv["shape"]) != (v["dtype"], v["shape"]):
            sys.exit(f"FAIL: {name}: {v['dtype']} {v['shape']} against {sv['dtype']} {sv['shape']} in {s}")
        a0, a1 = v["data_offsets"]
        b0, b1 = sv["data_offsets"]
        if a1 - a0 != b1 - b0:
            sys.exit(f"FAIL: {name}: {a1 - a0} bytes against {b1 - b0}")
        fa = handles.get(path) or handles.setdefault(path, open(path, "rb"))
        fb = handles.get(s) or handles.setdefault(s, open(s, "rb"))
        fa.seek(base + a0)
        fb.seek(sb + b0)
        left = a1 - a0
        while left:
            k = min(left, CHUNK)
            if fa.read(k) != fb.read(k):
                sys.exit(f"FAIL: {name}: bytes differ from {s}")
            left -= k
        n += 1
        nbytes += a1 - a0
    print(f"{path}: {n} tensors, {nbytes} bytes, every one identical to its source")


def main():
    a = sys.argv[1:]
    if len(a) >= 4 and a[0] == "native":
        cmd_native(a[1], a[2], [int(x) for x in a[3:]])
    elif len(a) == 4 and a[0] == "tables":
        cmd_tables(a[1], a[2], a[3])
    elif len(a) >= 3 and a[0] == "check":
        cmd_check(a[1], a[2:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
