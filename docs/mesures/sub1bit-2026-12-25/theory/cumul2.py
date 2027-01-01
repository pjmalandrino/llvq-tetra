import re,numpy as np
from a1 import M,R
for b in (0.5,0.75,1.0,1.5):
    d,f=M[b]; g=lambda k:float((f.get(k) or d[k])["kl"]); v=np.array([g((L,"mlp","neurons","coded"))+g((L,"attn","product","coded")) for L in range(28)]); C=np.cumsum(v)
    k={int(L):min(float(x) for x in re.findall(r"beta [\d.]+ ([\d.]+)",l)) for L,l in re.findall(r"block (\d+) dose [\d.]+: (.*)",(R/f"CR_b{b}_s0.log").read_text())}
    print(b,"ratio at blocks 0,3,8,14,20,27:",[round(k[i]/C[i],2) for i in (0,3,8,14,20,27) if i in k]," growth after block 3 over map:",round((k[27]-k[3])/(C[27]-C[3]),3), "blocks 0-3: run",round(k[3],3),"map",round(C[3],3),round(k[3]/C[3],3))
