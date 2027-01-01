import re,numpy as np
from pathlib import Path
R=Path.home()/"llvq-sub1bit-runs"
for name,p in (("q0.5",R/"CR_b0.5_s0.log"),("q1.0",R/"CR_b1.0_s0.log"),("q1.5",R/"CR_b1.5_s0.log"),("s0.5",R/"theory/smol_logs/0p5.log"),("s1.0",R/"theory/smol_logs/1p0.log"),("s1.5",R/"theory/smol_logs/1p5.log")):
    t=p.read_text(); d={}
    for L,ph,a,b in re.findall(r"block (\d+) phase ([\w+ ]+): .*?held out [\d.]+ -> [\d.]+ / ([\d.]+) -> ([\d.]+)",t): d.setdefault(ph,[]).append(np.log(float(b)/float(a)))
    s=[(int(L),float(a),float(b)) for L,a,b in re.findall(r"block (\d+) solve down: held-out loss ([\d.]+) -> ([\d.]+)",t)]
    dose={}
    kl=[]
    for L,be,k0,k5,k1 in re.findall(r"block (\d+) dose ([\d.]+): .*beta 0.0 ([\d.]+), beta 0.5 ([\d.]+), beta 1.0 ([\d.]+)",t): kl.append((float(k0),min(map(float,(k0,k5,k1)))))
    print(name,{k:round(float(np.mean(v)),4) for k,v in d.items()},"solve(b>0)",round(float(np.mean([np.log(b/a) for L,a,b in s if L>0])),4),"after last down",round(s[-1][2],3),"tail KL by block",[round(b,2) for a,b in kl][::4],"last",kl[-1],"dose KL gain sum",round(sum(np.log(b/a) for a,b in kl),3))
