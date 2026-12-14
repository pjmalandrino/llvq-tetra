"""Write llvq-files.json, the index `llvq pull` reads for Inkling 2 Mini, over a directory laid out as the Hub repo.

The library entry `inkling2:mini` (llvq-runtime/library.json) pins this index by size and sha256; the index pins
every file. Standard library only. Publishing the directory is the operator's decision; this script uploads nothing.

The directory, as the engine reads it once pulled (llvq-runtime/src/inkling.rs, LocalModel):

    config.json                      the text model's config (textonly/config.json)
    model.safetensors                the text-only checkpoint (textonly/model.safetensors)
    tokenizer.json                   the checkpoint's tokenizer
    chat_template.jinja              optional; checked against the template inkchat renders
    tables/embed.q4g64.llvqraw       the sealed file's two int4 tables
    tables/unembed.q4g64.llvqraw
    layers/L00.tar ... layers/L23.tar  one plain tar a layer: L00/VERIFIED and L00/codes/e000..e127.llvqrec
    attention.tar                    optional: the attention records of a smaller size, one plain tar of
                                     model.layers.{L}.attn.{name}.weight.llvqrec files, unpacked into attention/

A size that codes some attention matrices (LLVQ_XS: wq_du and wk_dv; LLVQ_XXS: all six) carries their records in
`attention.tar` and a `model.safetensors` without them (`slim_checkpoint.py`): the loader refuses a matrix given
both ways.

    tar --format ustar -cf <repo>/attention.tar -C <flat dir of the records> .

A layer archive holds the codes only, never the w13_hat/w2_hat reconstructions beside them:

    tar --format ustar -cf <repo>/layers/L06.tar -C <data>/layers L06/VERIFIED L06/codes

One archive a layer keeps the pull at about 30 requests: 3,100 files one by one would pass the Hub's 3,000
resolve requests per 5 minutes for an anonymous client.

    python3 ops/inkling/files_index.py <repo dir> [--context 32768] [--size LLVQ_XS]

`--size` writes the index of a smaller size kept in the same repository. The size owns two files, in its directory:
`<size>/model.safetensors` and `<size>/attention.tar`. Every other file is the repository's own, shared with the
size at its root, so nothing is stored twice. The index goes to `<size>/llvq-files.json`; its paths stay relative
to the root of the repository, which is what `llvq pull` resolves them against.

The larger sizes (LLVQ_M, LLVQ_L, LLVQ_XL, LLVQ_XXL, the rungs b03, b11, b18 and t24 of
`docs/mesures/inkling-curve-2026-12-05.txt`, ladder B of `order_b.json`) give some layers back in a richer form,
from two more shared directories at the root:

    native/L00.safetensors ... native/L19.safetensors   the layer's experts as the native checkpoint stores them
                                                         (`range_files.py native`), read by the engine as is
    int4/L20.tar ... int4/L23.tar                        one plain tar a layer, L20/VERIFIED and
                                                         L20/codes/e000..e127.llvqrec, int4 g128 (`bin/inkint4`),
                                                         unpacked into int4/

A larger size lists the lattice archives of its lattice layers only, the native files and int4 archives of its other
layers, and the shared plain files; it owns no file, except LLVQ_XXL, which owns `LLVQ_XXL/model.safetensors` (the
text-only checkpoint with the two BF16 tables, `range_files.py tables`) and lists no int4 table: its local file
names the fused stack explicitly, which then reads the tables of the checkpoint. The root index and the indexes of
LLVQ_XS and LLVQ_XXS list none of these files.

The block drafter of the speculative loop (`llvq serve`, on CUDA by default under the fused stack) sits at the root
too, shared by every size:

    mtp.safetensors                  the drafter's weights, the file of thinkingmachines/Inkling-2-Mini (apache-2.0)
    mtp-config.json                  its shape, ops/inkling/mtp-config-2026-12-11.json byte for byte

An index lists them only with `--drafter head`, and its local file then names them (`"mtp"`, `"mtp_config"`,
`"drafter": "head"`); without it they are skipped, and the engine serves that size on the plain loop. Release 0.1.6
gives the drafter to the root index (LLVQ_S) only, the one size the speculative loop was measured on.
"""

import argparse
import hashlib
import json
import os
import re
import sys

LAYER = re.compile(r"^layers/L\d\d\.tar$")
ATTENTION = "attention.tar"
SIZE = re.compile(r"^LLVQ_[A-Z]+$")
NATIVE = re.compile(r"^native/L(\d\d)\.safetensors$")
INT4 = re.compile(r"^int4/L(\d\d)\.tar$")
TABLE_FILES = {"tables/embed.q4g64.llvqraw", "tables/unembed.q4g64.llvqraw"}
# The forms of the larger sizes: ladder B's first 3, 11, 18 and 24 steps (order_b.json), t24 with BF16 tables.
RANGE = {
    "LLVQ_M": {"native": [19], "int4": [20, 21], "tables": True},
    "LLVQ_L": {"native": [7, 8, 9, 10, 11, 18, 19], "int4": [20, 21, 22, 23], "tables": True},
    "LLVQ_XL": {"native": list(range(6, 20)), "int4": [20, 21, 22, 23], "tables": True},
    "LLVQ_XXL": {"native": list(range(0, 20)), "int4": [20, 21, 22, 23], "tables": False},
}
PLAIN = {"config.json", "model.safetensors", "tokenizer.json", "chat_template.jinja",
         "tables/embed.q4g64.llvqraw", "tables/unembed.q4g64.llvqraw"}
REQUIRED = PLAIN - {"chat_template.jinja"}
DRAFTER = {"mtp": "mtp.safetensors", "mtp_config": "mtp-config.json"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--context", type=int, default=None)
    ap.add_argument("--size", default=None, help="a size kept in its own directory of the repository, e.g. LLVQ_XS")
    ap.add_argument("--drafter", choices=["head"], default=None,
                    help="list the block drafter's two root files and name them in the local file")
    a = ap.parse_args()
    if a.drafter:
        for rel in DRAFTER.values():
            if not os.path.isfile(os.path.join(a.repo, rel)):
                sys.exit(f"refused: --drafter {a.drafter}: missing {rel}")
    if a.size is not None and not SIZE.match(a.size):
        sys.exit(f"refused: --size {a.size!r}; a name like LLVQ_XS")
    rng = RANGE.get(a.size)
    if rng is None:
        own = {} if a.size is None else {"model.safetensors": f"{a.size}/model.safetensors", ATTENTION: f"{a.size}/{ATTENTION}"}
        native, int4, keep_tables = set(), set(), True
    else:
        own = {} if rng["tables"] else {"model.safetensors": f"{a.size}/model.safetensors"}
        native, int4, keep_tables = set(rng["native"]), set(rng["int4"]), rng["tables"]
        for rel in [f"native/L{L:02d}.safetensors" for L in sorted(native)] + [f"int4/L{L:02d}.tar" for L in sorted(int4)]:
            if not os.path.isfile(os.path.join(a.repo, rel)):
                sys.exit(f"refused: missing {rel}")
    if a.size is not None:
        for part, rel in own.items():
            if not os.path.isfile(os.path.join(a.repo, rel)):
                sys.exit(f"refused: missing {rel}")
        extra = sorted(set(os.listdir(os.path.join(a.repo, a.size))) - {os.path.basename(r) for r in own.values()} - {"llvq-files.json"})
        if extra:
            sys.exit(f"refused: {a.size}/{extra[0]} is not a file a size owns")
    files, seen = [], set()
    for root, _, names in os.walk(a.repo):
        for n in names:
            rel = os.path.relpath(os.path.join(root, n), a.repo).replace(os.sep, "/")
            if rel == "llvq-files.json" or rel.startswith(".") or "/." in rel:
                continue
            if SIZE.match(rel.split("/")[0]):
                continue  # a size's directory: its two files are taken below, another size's are not this index's
            if rel in ("README.md", ".gitattributes") or rel.startswith(("brand/", "figures/")):
                continue  # the card and its images, which the engine does not read
            if rel in DRAFTER.values() and not a.drafter:
                continue  # the drafter's files, listed only with --drafter
            mn, mi = NATIVE.match(rel), INT4.match(rel)
            if rel not in PLAIN and rel not in DRAFTER.values() and rel != ATTENTION and not LAYER.match(rel) and not mn and not mi:
                sys.exit(f"refused: {rel} is neither a part the engine reads nor a layer archive")
            if mn and int(mn.group(1)) not in native or mi and int(mi.group(1)) not in int4:
                continue  # a layer form of the larger sizes that this index does not use
            if LAYER.match(rel) and int(rel[8:10]) in native | int4:
                continue  # the layer comes in a richer form
            if rel in TABLE_FILES and not keep_tables:
                continue  # the tables come in BF16 in the size's checkpoint
            if rel in own:
                continue  # the size brings its own
            p = os.path.join(a.repo, rel)
            e = {"path": rel, "size": os.path.getsize(p), "sha256": sha256(p)}
            if LAYER.match(rel):
                e["unpack"] = "layers"
            if rel == ATTENTION:
                e["unpack"] = "attention"
            if mi:
                e["unpack"] = "int4"
            files.append(e)
            seen.add(rel)
    for part, rel in own.items():
        p = os.path.join(a.repo, rel)
        e = {"path": rel, "size": os.path.getsize(p), "sha256": sha256(p)}
        if part == ATTENTION:
            e["unpack"] = f"{a.size}/attention"
        files.append(e)
        seen.add(part)
    missing = sorted(REQUIRED - seen - (set() if keep_tables else TABLE_FILES))
    if missing:
        sys.exit(f"refused: missing {', '.join(missing)}")
    lattice = sorted(int(r[8:10]) for r in seen if LAYER.match(r))
    if not lattice and len(native | int4) < 24:
        sys.exit("refused: no layer archive")
    given = sorted(lattice + sorted(native) + sorted(int4))
    if rng is not None and given != list(range(24)):
        sys.exit(f"refused: layers given {given}, every layer once is 0 to 23")
    files.sort(key=lambda e: e["path"])
    local = {"config": "config.json", "checkpoint": own.get("model.safetensors", "model.safetensors"), "layers": "layers",
             "tokenizer": "tokenizer.json", "tables": "tables"}
    if not lattice:
        del local["layers"]
    if native:
        local["native"] = "native"
    if int4:
        local["int4"] = "int4"
    if not keep_tables:
        del local["tables"]
        local["stack"] = "fused"
    if ATTENTION in seen:
        local["attention"] = "attention" if a.size is None else f"{a.size}/attention"
    if a.context:
        local["context"] = a.context
    if a.drafter:
        local.update(DRAFTER)
        local["drafter"] = a.drafter
    index = {"schema": 1, "family": "inkling2", "files": files, "local": local}
    out = os.path.join(a.repo, *([a.size] if a.size else []), "llvq-files.json")
    text = json.dumps(index, indent=2) + "\n"
    with open(out, "w") as f:
        f.write(text)
    total = sum(e["size"] for e in files)
    print(f"{out}: {len(files)} files, {total} bytes to download")
    print(f"library pins: \"size\": {len(text.encode())}, \"sha256\": \"{hashlib.sha256(text.encode()).hexdigest()}\", "
          f"\"download_size\": {total}")


if __name__ == "__main__":
    main()
