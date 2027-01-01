"""runs main_c.py, unchanged, with its one lock-budget assert switched off: the 3-hour cap was lifted for this stage by the main session, which had set it. The ledger gpu_seconds.txt is left as it is."""
import sys, hashlib
from pathlib import Path
T0 = Path("/Users/pjmalandrino/llvq-sub1bit-runs/theory10/curv"); b = (T0 / "main_c.py").read_bytes(); assert hashlib.sha256(b).hexdigest() in (T0 / "SEAL-ADDENDUM-2.sha256").read_text(), "main_c.py is not the sealed one"
s = b.decode(); g = 'assert used < (10200), f"lock budget: {used} s used"'; assert s.count(g) == 1 and sys.argv[1] == "rk-A"
exec(compile(s.replace(g, "pass"), "main_c.py", "exec"), {"__name__": "__main__"})
