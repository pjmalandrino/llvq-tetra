"""Across the 24 mixtures of a1.log: does the error of the GROUP's output rank the KL? and the sum of the four per-matrix errors?"""
import re,numpy as np; from scipy.stats import spearmanr; t=open("a1.log").read()
for L in ("26","14","3"):
    e={(m[0],c):float(m[i]) for m in re.findall(rf"\] {L} (\w) held-out relative output error, positions 1..: rtn ([\d.]+) gptq ([\d.]+)",t) for c,i in (("R",1),("G",2),("0",1)) }
    r=re.findall(rf"\] {L} ([RG0]{{4}}) \(qkvo\)\s+KL ([\d.]+).*?over \|g\|2 ([\d.]+).*?pattern KL ([\d.]+)",t); kl=[float(x[1]) for x in r]; o=[float(x[2]) for x in r]; s=[sum(0 if c=="0" else e[m,c] for m,c in zip("qkvo",x[0])) for x in r]
    full=[i for i,x in enumerate(r) if "0" not in x[0]]
    print("block",L,"mixtures",len(r),"rank of KL with the group's output error",round(spearmanr(kl,o)[0],2),"with the sum of the four matrix errors",round(spearmanr(kl,s)[0],2),"| the",len(full),"fully coded ones:",round(spearmanr(np.array(kl)[full],np.array(o)[full])[0],2),round(spearmanr(np.array(kl)[full],np.array(s)[full])[0],2))
    print("   effect of switching one matrix rounding -> GPTQ, mean over the available pairs, % of KL:",{m:round(100*np.mean([kl[j]/kl[i]-1 for i in full for j in full if all((r[i][0][a]==r[j][0][a]) or a==b for a in range(4)) and r[i][0][b]=="R" and r[j][0][b]=="G"])) for b,m in enumerate("qkvo")})
