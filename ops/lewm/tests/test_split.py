"""Prereg LEWM-G control 5: the calib, latent and eval episode sets are disjoint."""

import hashlib
import json
from pathlib import Path

SPLIT = Path(__file__).resolve().parent.parent / "split.json"


def test_split_sets_are_disjoint_and_cover_every_episode():
    s = json.loads(SPLIT.read_text())
    calib, latent, ev = set(s["calib"]), set(s["latent"]), set(s["eval"])
    assert len(calib) == len(s["calib"]) == 2000
    assert len(latent) == len(s["latent"]) == 1000
    assert len(ev) == len(s["eval"]) == 15685
    assert not calib & latent and not calib & ev and not latent & ev
    assert calib | latent | ev == set(range(s["n_episodes"]))


def test_split_follows_its_written_hash_rule():
    s = json.loads(SPLIT.read_text())
    ids = range(s["n_episodes"])
    order = sorted(ids, key=lambda e: hashlib.sha256(f"lewm-g-split-2026-12-15:{e}".encode()).hexdigest())
    assert sorted(order[:2000]) == s["calib"]
    assert sorted(order[2000:3000]) == s["latent"]
    assert sorted(order[3000:]) == s["eval"]
