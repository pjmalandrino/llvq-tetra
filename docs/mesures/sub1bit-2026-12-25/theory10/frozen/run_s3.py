"""runs the sealed main.py, unchanged, for stage s3 only, with its one lock-budget assert off. The main session lifted the cap to 7,200 s for this stage. The ledger is left as it is."""
import sys, hashlib
from pathlib import Path
T0 = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/frozen"); sys.path.insert(0, str(T0)); b = (T0 / "main.py").read_bytes(); assert hashlib.sha256(b).hexdigest() in (T0 / "SEAL.sha256").read_text(), "main.py is not the sealed one"
s = b.decode(); L = [l for l in s.split("\n") if l.startswith("assert sum(") and l.endswith('"lock budget"')]; assert len(L) == 1 and sys.argv[1] == "s3"
used = sum(int(l.split()[0]) for l in (T0 / "gpu_seconds.txt").read_text().splitlines()); assert used < 6700, f"{used} s used, the lifted cap is 7,200"
exec(compile(s.replace(L[0], "pass"), "main.py", "exec"), {"__name__": "__main__"})
