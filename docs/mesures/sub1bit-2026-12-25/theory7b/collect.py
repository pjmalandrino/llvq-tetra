"""every (before, after) pair of a global stage on disk. Excludes any Pleias run at 0.75 and 1.5 b/w by name."""
import json,math,os
from pathlib import Path
R=Path.home()/"llvq-sub1bit-runs"; out=[]
for p in sorted(R.rglob("result.json")):
    s=str(p.relative_to(R))
    if "Pleias" in s and ("b0.75" in s or "b1.5" in s): continue
    if "_test" in s: continue
    try: d=json.load(open(p))
    except Exception: continue
    if not (isinstance(d.get("before"),dict) and isinstance(d.get("after"),dict)): continue
    a=d.get("args",{}); 
    if a.get("eval_split","validation")=="test": continue
    fp=(d.get("fp") or {}).get("ppl"); b,c=d["before"].get("ppl"),d["after"].get("ppl")
    if not fp or not b or not c: print("incomplete",s,fp,b,c); continue
    cu=d.get("curve") or []; Z,F=math.log(b/fp),math.log(c/fp)
    print(f"{s[:-12]},{a.get('model')},{a.get('steps')},{a.get('windows')},{a.get('eval_split')},{d['before'].get('windows')},{fp:.4f},{Z:.4f},{F:.4f},{F/Z:.4f},{cu[0]['held_kl'] if cu else 0:.4f},{cu[-1]['held_kl'] if cu else 0:.4f}")
