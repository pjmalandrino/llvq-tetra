#!/usr/bin/env python3
"""Build the DOCJEPA bench and its vectors.

The bench is Docling Studio's: `experiments/laya-nav-test/finetune/` on the branch
`experiment/laya-nav-test` of scub-france/docling-studio, at 955515f. Its `build_qasper.py` keeps only
the first 400 characters of a section. This script imports that file's own functions, so the questions,
their order and their relevance are the branch's, and keeps what the branch drops: the whole text of each
section and the evidence paragraphs. `--check` compares the result with the branch's own output files.

Vectors come from all-MiniLM-L6-v2, which truncates at 256 tokens: a text longer than one window is the
mean of the vectors of its consecutive windows, normalised.

Usage:
    python build_embed.py --branch <dir holding build_qasper.py and shared.py> --out <dir> [--check]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
WINDOW = 254  # tokens of text in one window; [CLS] and [SEP] make 256


def build(branch: Path) -> tuple[dict, dict]:
    sys.path.insert(0, str(branch))
    import build_qasper as bq  # the branch's own code
    from shared import passage

    papers: dict[str, dict] = {}
    questions: dict[str, list[dict]] = {}
    for split in bq.SPLITS:
        rows = []
        for row in bq.pq.read_table(bq.download(split)).to_pylist():
            sections = bq.paper_sections(row)
            if not sections:
                continue
            exact = {p: i for i, s in enumerate(sections) for p in s["paragraphs"]}
            papers[row["id"]] = {
                "split": split,
                "crumbs": [" › ".join(s["crumbs"]) for s in sections],
                "texts": [" ".join(s["paragraphs"]) for s in sections],
                "passages": [passage(s["crumbs"], " ".join(s["paragraphs"])) for s in sections],
                "depth": [len(s["crumbs"]) for s in sections],
            }
            qas = row.get("qas") or {}
            for question, qid, answers in zip(
                qas.get("question") or [], qas.get("question_id") or [], qas.get("answers") or []
            ):
                hits: Counter = Counter()
                annotators = 0
                evidence: list[str] = []
                for answer in (answers or {}).get("answer") or []:
                    if answer.get("unanswerable"):
                        continue
                    found = set()
                    for ev in answer.get("evidence") or []:
                        ev = bq.norm(ev)
                        if not ev or ev.startswith("FLOAT SELECTED"):
                            continue
                        idx = bq.locate(ev, sections, exact)
                        if idx is not None:
                            found.add(idx)
                            if ev not in evidence:
                                evidence.append(ev)
                    if found:
                        annotators += 1
                        hits.update(found)
                if not annotators:
                    continue
                rows.append({
                    "paper_id": row["id"], "question_id": qid, "question": bq.norm(question),
                    "relevance": [round(hits[i] / annotators, 4) for i in range(len(sections))],
                    "evidence": evidence,
                })
        questions[split] = rows
    return papers, questions


def check(branch: Path, papers: dict, questions: dict) -> None:
    """Same questions, same order, same passages and relevance as the branch's own files."""
    for split, rows in questions.items():
        theirs = [json.loads(line) for line in (branch / "data" / f"{split}.questions.jsonl").open()]
        assert len(theirs) == len(rows), (split, len(theirs), len(rows))
        for a, b in zip(theirs, rows):
            assert a["question_id"] == b["question_id"] and a["question"] == b["question"], split
            assert a["relevance"] == b["relevance"], (split, a["question_id"])
            assert a["passages"] == papers[b["paper_id"]]["passages"], (split, a["question_id"])
        print(f"check {split}: {len(rows)} questions identical to the branch's file")


class Embedder:
    def __init__(self, local: Path | None = None) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        # `local` is a folder holding the files of EMBEDDER at EMBEDDER_REVISION, for a machine whose
        # network does not reach the Hub's large-file store.
        source, kw = (str(local), {}) if local else (EMBEDDER, {"revision": EMBEDDER_REVISION})
        self.tok = AutoTokenizer.from_pretrained(source, **kw)
        self.model = AutoModel.from_pretrained(source, **kw).eval()

    def windows(self, text: str) -> list[list[int]]:
        ids = self.tok(text, add_special_tokens=False)["input_ids"] or [self.tok.unk_token_id]
        cls, sep = self.tok.cls_token_id, self.tok.sep_token_id
        return [[cls, *ids[i : i + WINDOW], sep] for i in range(0, len(ids), WINDOW)]

    def embed(self, texts: list[str], batch: int = 64, label: str = "") -> np.ndarray:
        torch = self.torch
        wins, owner = [], []
        for t, text in enumerate(texts):
            for w in self.windows(text):
                wins.append(w)
                owner.append(t)
        order = sorted(range(len(wins)), key=lambda i: len(wins[i]))
        vecs = np.zeros((len(wins), 384), dtype=np.float32)
        start = time.time()
        with torch.no_grad():
            for b in range(0, len(order), batch):
                idx = order[b : b + batch]
                width = max(len(wins[i]) for i in idx)
                ids = torch.full((len(idx), width), self.tok.pad_token_id)
                mask = torch.zeros((len(idx), width), dtype=torch.long)
                for r, i in enumerate(idx):
                    ids[r, : len(wins[i])] = torch.tensor(wins[i])
                    mask[r, : len(wins[i])] = 1
                hidden = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
                m = mask.unsqueeze(-1).float()
                pooled = (hidden * m).sum(1) / m.sum(1)
                vecs[idx] = torch.nn.functional.normalize(pooled, dim=-1).numpy()
                if (b // batch) % 50 == 0:
                    print(f"  {label} {b + len(idx)}/{len(wins)} windows, {time.time() - start:.0f} s", flush=True)
        out = np.zeros((len(texts), 384), dtype=np.float32)
        np.add.at(out, np.array(owner), vecs)
        out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
        print(f"  {label}: {len(texts)} texts, {len(wins)} windows, {time.time() - start:.0f} s", flush=True)
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--branch", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--embedder", type=Path, help="local folder with the embedder's files at the pinned revision")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    papers, questions = build(args.branch)
    for split, rows in questions.items():
        print(f"{split}: {sum(p['split'] == split for p in papers.values())} papers, {len(rows)} questions kept")
    if args.check:
        check(args.branch, papers, questions)

    emb = Embedder(args.embedder)
    pids = list(papers)
    offsets, n = {}, 0
    for pid in pids:
        offsets[pid] = n
        n += len(papers[pid]["texts"])
    content = emb.embed([t for pid in pids for t in papers[pid]["texts"]], label="sections")
    crumbs = emb.embed([c for pid in pids for c in papers[pid]["crumbs"]], label="breadcrumbs")
    passages = emb.embed([c for pid in pids for c in papers[pid]["passages"]], label="passages")
    np.savez(args.out / "sections.npz", content=content, crumbs=crumbs, passages=passages)

    meta = {"papers": {pid: {"split": papers[pid]["split"], "offset": offsets[pid],
                             "n": len(papers[pid]["texts"]), "depth": papers[pid]["depth"],
                             "chars": [len(t) for t in papers[pid]["texts"]]} for pid in pids},
            "questions": {}}
    for split, rows in questions.items():
        q = emb.embed([r["question"] for r in rows], label=f"{split} questions")
        # One evidence vector per question: the mean of its paragraphs' vectors, normalised.
        flat = [e for r in rows for e in r["evidence"]]
        ev = emb.embed(flat, label=f"{split} evidence")
        y, k = np.zeros_like(q), 0
        for i, r in enumerate(rows):
            y[i] = ev[k : k + len(r["evidence"])].mean(0)
            k += len(r["evidence"])
        y /= np.linalg.norm(y, axis=1, keepdims=True) + 1e-12
        np.savez(args.out / f"{split}.npz", q=q, y=y)
        meta["questions"][split] = [{"id": r["question_id"], "paper": r["paper_id"],
                                     "relevance": r["relevance"]} for r in rows]
    (args.out / "meta.json").write_text(json.dumps(meta))
    print("done")


if __name__ == "__main__":
    main()
