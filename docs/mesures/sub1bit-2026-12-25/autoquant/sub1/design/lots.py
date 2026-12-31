"""Window ids and sha256 of the evaluation lots F, V20 and C4. CPU, tokenizer only, no model. Slices validation chunks 0..63 and nothing after."""
import os, glob, gzip, json, hashlib
os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, transformers
from pathlib import Path
RR = Path.home()/"llvq-sub1bit-runs"; H = Path.home()/".cache/huggingface/hub"; N = 2048
sha = lambda a: hashlib.sha256(np.ascontiguousarray(a, np.int64).tobytes()).hexdigest()
v = np.load(RR/"autoquant/sub1/hand/cache/ids_da87bfb608c1_validation.npy", mmap_mode="r")
V20 = np.array(v[:20*N]).reshape(20, N); F = np.array(v[20*N:64*N]).reshape(44, N)
shard = glob.glob(str(H/"datasets--allenai--c4/snapshots/*/en/c4-validation.00001-of-00008.json.gz"))[0]
old, new, n = [], [], 0                                # `old` is the document rule of deep/domain/build.py: stop once past 900,000 characters
for l in gzip.open(shard, "rt"):
    t = json.loads(l)["text"]
    if n <= 900_000: old.append(t); n += len(t)
    else:
        new.append(t)
        if sum(map(len, new[-1:])) and len(new) >= 400: break
tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B-Base", revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd")
enc = lambda d: np.asarray(tok("\n\n".join(d), add_special_tokens=False)["input_ids"], np.int64)
seen = np.load(RR/"deep/domain/ids_c4.npy"); a = enc(old)
same = len(a) == len(seen) and bool((a == seen).all()); ids = enc(new); assert same and len(ids) >= 44*N, (same, len(ids))
C4 = ids[:44*N].reshape(44, N); np.save(Path(__file__).with_name("c4_lot.npy"), C4)
out = dict(V20=sha(V20), F=sha(F), C4=sha(C4), c4_docs_already_read=len(old), c4_first_document=len(old), c4_documents_joined=len(new), c4_tokens=len(ids), old_stream_reproduced=same,
  definition="2,048-token windows, positions 0..2046 scored; V20 validation chunks 0-19, F chunks 20-63, C4 shard en/c4-validation.00001-of-00008 (snapshot 1588ec45), documents after those of deep/domain/ids_c4.npy, joined by a blank line, no special token")
Path(__file__).with_name("lots.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
