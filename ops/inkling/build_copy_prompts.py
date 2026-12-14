"""Build ops/inkling/spec-prompts-copy-edit-2026-12-12.json, the edit prompts of the copy drafter's card job.

Four source files written for this set (ops/inkling/copy-edit-2026-12-12/, original code, 168 to 198 lines, 1,660 to 2,066
tokens, four languages), each with a request to rewrite it whole with one rename. The ids are the served chat template as the
held-out file holds it: its first 14 ids (system turn, "Thinking effort level: 0.9", then the user turn's opening),
the user text encoded with no special tokens, then 200010 (end of message). The template is read from
spec-prompts-heldout-2026-12-12.json and checked there: every held-out prompt re-encodes to its own ids this way.

    uv run --with tokenizers python -I ops/inkling/build_copy_prompts.py <tokenizer.json> [--check]

--check rebuilds in memory and refuses if the committed file differs.
"""

import hashlib
import json
import os
import sys

from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "copy-edit-2026-12-12")
OUT = os.path.join(HERE, "spec-prompts-copy-edit-2026-12-12.json")
HELDOUT = os.path.join(HERE, "spec-prompts-heldout-2026-12-12.json")
END = 200010

# (id, file, language for the fence, what it is, old name, new name, kind of name)
EDITS = [
    ("edit-py-ledger", "ledger.py", "python", "a Python module", "format_cents", "cents_text", "function"),
    ("edit-ts-lru", "lru.ts", "typescript", "a TypeScript module", "shrink", "evictToFit", "method"),
    ("edit-rs-ratelimit", "ratelimit.rs", "rust", "a Rust module", "check_n", "check_cost", "method"),
    ("edit-go-ini", "ini.go", "go", "a Go package", "parseValue", "unquoteValue", "function"),
]


def build(tk):
    held = json.load(open(HELDOUT))
    prefix = held["prompts"][0]["ids"][:14]
    for p in held["prompts"]:
        ids = p["ids"]
        assert ids[:14] == prefix and ids[-1] == END, p["id"]
        user = tk.decode(ids[14:-1], skip_special_tokens=False)
        assert tk.encode(user, add_special_tokens=False).ids == ids[14:-1], p["id"]
    prompts, notes = [], []
    for pid, name, fence, what, old, new, kind in EDITS:
        text = open(os.path.join(SRC, name), encoding="utf-8").read()
        assert text.count(old) >= 2, (name, old)
        user = (f"Here is {what}.\n\n```{fence}\n{text}```\n\nRewrite the complete file with exactly one change: rename "
                f"the {kind} `{old}` to `{new}`, in its definition and at every use. Keep everything else byte for byte. "
                f"Output only the full updated file in a single code block, with no explanation.")
        body = tk.encode(user, add_special_tokens=False).ids
        file_tokens = len(tk.encode(text, add_special_tokens=False).ids)
        prompts.append({"kind": "edit", "id": pid, "ids": prefix + body + [END]})
        notes.append({"id": pid, "file": name, "file_sha256": hashlib.sha256(text.encode()).hexdigest(),
                      "file_lines": text.count("\n"), "file_tokens": file_tokens, "rename": [old, new],
                      "occurrences": text.count(old), "prompt_tokens": len(prefix) + len(body) + 1})
    return {
        "_comment": "Edit prompts of the copy drafter on CUDA (proofs/preregistration-inkling-copy-cuda-2026-12-12.md): "
                    "four source files written for this set (ops/inkling/copy-edit-2026-12-12/), each to be rewritten "
                    "whole with one rename, in the served chat template of spec-prompts-heldout-2026-12-12.json. "
                    "Built by ops/inkling/build_copy_prompts.py. Used by no tuning run.",
        "stop": [END],
        "files": notes,
        "prompts": prompts,
    }


def main(argv):
    if not argv or len(argv) > 2 or (len(argv) == 2 and argv[1] != "--check"):
        print(__doc__, file=sys.stderr)
        return 2
    d = build(Tokenizer.from_file(argv[0]))
    text = json.dumps(d, indent=1) + "\n"
    if len(argv) == 2:
        same = open(OUT).read() == text
        print("spec-prompts-copy-edit: " + ("identical to the rebuild" if same else "DIFFERS from the rebuild"))
        return 0 if same else 1
    open(OUT, "w").write(text)
    for n in d["files"]:
        print(f"{n['id']}: {n['file_lines']} lines, {n['file_tokens']} file tokens, prompt {n['prompt_tokens']} tokens, "
              f"{n['occurrences']} occurrences of {n['rename'][0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
