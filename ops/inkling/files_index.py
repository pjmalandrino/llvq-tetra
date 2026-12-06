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
PLAIN = {"config.json", "model.safetensors", "tokenizer.json", "chat_template.jinja",
         "tables/embed.q4g64.llvqraw", "tables/unembed.q4g64.llvqraw"}
REQUIRED = PLAIN - {"chat_template.jinja"}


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
    a = ap.parse_args()
    if a.size is not None and not SIZE.match(a.size):
        sys.exit(f"refused: --size {a.size!r}; a name like LLVQ_XS")
    own = {} if a.size is None else {"model.safetensors": f"{a.size}/model.safetensors", ATTENTION: f"{a.size}/{ATTENTION}"}
    if a.size is not None:
        for part, rel in own.items():
            if not os.path.isfile(os.path.join(a.repo, rel)):
                sys.exit(f"refused: missing {rel}")
        extra = sorted(set(os.listdir(os.path.join(a.repo, a.size))) - {"model.safetensors", ATTENTION, "llvq-files.json"})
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
            if rel not in PLAIN and rel != ATTENTION and not LAYER.match(rel):
                sys.exit(f"refused: {rel} is neither a part the engine reads nor a layer archive")
            if rel in own:
                continue  # the size brings its own
            p = os.path.join(a.repo, rel)
            e = {"path": rel, "size": os.path.getsize(p), "sha256": sha256(p)}
            if LAYER.match(rel):
                e["unpack"] = "layers"
            if rel == ATTENTION:
                e["unpack"] = "attention"
            files.append(e)
            seen.add(rel)
    for part, rel in own.items():
        p = os.path.join(a.repo, rel)
        e = {"path": rel, "size": os.path.getsize(p), "sha256": sha256(p)}
        if part == ATTENTION:
            e["unpack"] = f"{a.size}/attention"
        files.append(e)
        seen.add(part)
    missing = sorted(REQUIRED - seen)
    if missing:
        sys.exit(f"refused: missing {', '.join(missing)}")
    if not any(LAYER.match(r) for r in seen):
        sys.exit("refused: no layer archive")
    files.sort(key=lambda e: e["path"])
    local = {"config": "config.json", "checkpoint": own.get("model.safetensors", "model.safetensors"), "layers": "layers",
             "tokenizer": "tokenizer.json", "tables": "tables"}
    if ATTENTION in seen:
        local["attention"] = "attention" if a.size is None else f"{a.size}/attention"
    if a.context:
        local["context"] = a.context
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
