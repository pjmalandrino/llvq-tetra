"""usage: judge.py  -> table of joints, paired changes, verdicts; joints.csv (by window)"""
import numpy as np,csv; from pathlib import Path
S=Path(__file__).resolve().parent; L=lambda a,t,w="all":np.load(S/f"d/{a}_{t}_{w}.npy"); A=("r3","g3i0","one1"); M={}; rows=[]
for a in A:
    r0=L(a,"R0"); pl=L(a,"plain"); print(a,"plain",round(pl.mean(),5),"R0",round(r0.mean(),5),f"gate {abs(r0.mean()/pl.mean()-1):.1e}")
    for w in ("all","att","mlp"):
        for t in ("R1","R2","R3","R4"):
            if not all((S/f"d/{a}_{t}{x}_{w}.npy").exists() for x in "ab"): continue
            D=[L(a,t+x,w) for x in "ab"]; m=(D[0]+D[1])/2-r0; pc=100*m.mean()/r0.mean(); se=100*m.std(ddof=1)/8**.5/r0.mean(); dr=[100*(x.mean()/r0.mean()-1) for x in D]; M[a,t,w]=(pc,se,dr)
            print(f"  {w} {t}: joint {np.mean(D):.4f} | change {pc:+.1f} % (se {se:.1f}) | draws {dr[0]:+.1f}, {dr[1]:+.1f} | windows lowered {(m<0).sum()}/8"); rows+=[[a,w,t,x,i,f"{v:.6g}",f"{r0[i]:.6g}"] for x,d in zip("ab",D) for i,v in enumerate(d)]
g=lambda t,f:[f(*M[a,t,"all"][:2]) for a in A]
print("O1 all |R1|<5:",g("R1",lambda p,s:abs(p)<5)); print("O2 |R2|>5 on 2:",g("R2",lambda p,s:abs(p)>5)); print("O3 R1<0:",g("R1",lambda p,s:p<0),"R3<0:",g("R3",lambda p,s:p<0)); print("dead |R1|>10 on 2:",g("R1",lambda p,s:abs(p)>10)); print("distance of |R1| to 5 and 10 in se:",[(round((abs(M[a,'R1','all'][0])-x)/M[a,'R1','all'][1],1)) for a in A for x in (5,10)])
with open(S/"joints.csv","w",newline="") as f: x=csv.writer(f); x.writerow("arm where transform draw window kl kl_R0".split()); x.writerows(rows)
