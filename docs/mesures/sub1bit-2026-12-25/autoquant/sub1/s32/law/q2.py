"""Question 2: differences between arms split by kind and depth; the in-place witness of X."""
from data import *
b,k,g=x_values(); TRUE=(b[:,0:1]-k[:,0]).mean(0); SX=k[:,4].mean(0); GX=g.mean(0)
P={n:PR[n] for n in("S1","R","L","REP")}; P["TRUE"]=r*TRUE[:,None]; P["R-S1"]=r*(SL["R"]-sh)[:,None]; P["HLR"]=PR["HLR"]; P["IREAL"]=PR["IREAL"]
D4=np.minimum(BLK//7,3)
def cut(a,c,t):
    x,y=LEV[a],LEV[c] if c else h; ch=x!=y; d={p:gains(P[p],x)-gains(P[p],y) for p in P}; db=(SIZE[I,x]-SIZE[I,y])/1e6
    re=real(a,"F")-(real(c,"F") if c else 0); print(f"\n{t}: {ch.sum()} groups change (q+k,v+o,MLP {[int(ch[KIND==q].sum()) for q in range(3)]}), realised F {re.mean():+.4f}"+(f", C4 {(real(a,'C4')-(real(c,'C4') if c else 0)).mean():+.4f}" if real(a,'C4') is not None and (not c or real(c,'C4') is not None) else ""))
    print(" part        n   Mbit "+"".join(f"{p:>9}" for p in P))
    for nm,m in [("all",ch)]+[(KINDS[q],ch&(KIND==q)) for q in range(3)]+[(f"blk{7*e}-{7*e+6}",ch&(D4==e)) for e in range(4)]+[("up",ch&(db>0)),("down",ch&(db<0))]:
        print(f" {nm:9}{m.sum():4d} {db[m].sum():+7.2f}"+"".join(f"{d[p][m].sum():+9.4f}" for p in P))
    o=np.argsort(-abs(d["R"]))[:8]; print("  largest under R:"," ".join(f"{BLK[i]}{KINDS[KIND[i]]}:R{d['R'][i]:+.3f}/S1{d['S1'][i]:+.3f}/L{d['L'][i]:+.3f}/REP{d['REP'][i]:+.3f}/T{d['TRUE'][i]:+.3f}" for i in o))
for a,c in (("S2vo",None),("PAIRvo",None),("PAIRvo","S2vo"),("S3ROB","S3"),("S3ROB","S2"),("S3","S2"),("S2","S2vo"),("S2",None),("S3",None),("S3ROB",None),("X",None)): cut(a,c,f"{a} against {c or 'HAND'}")
print("\nWEIGHT OF A GROUP against TRUE (X, full restoration), median ratio and Spearman, by kind and depth")
W=dict(S1=sh,R=SL["R"],L=SL["L"],REP=SL["REP"],HLR=SL["HLR"],SOLOX=SX,GRADX=GX,**{"R-S1":SL["R"]-sh})
print(" part      sum TRUE "+"".join(f"{n:>16}" for n in W))
for nm,m in [("all",I>=0)]+[(KINDS[q],KIND==q) for q in range(3)]+[(f"blk{a}-{e}",(BLK>=a)&(BLK<=e)) for a,e in((0,0),(1,3),(4,9),(10,17),(18,24),(25,27))]+[(f"{KINDS[q]} {a}-{e}",(KIND==q)&(BLK>=a)&(BLK<=e)) for q in range(3) for a,e in((0,3),(4,24),(25,27))]:
    print(f" {nm:11}{TRUE[m].sum():+.4f} "+"".join(f" {w[m].sum()/TRUE[m].sum():+6.2f} ({spearmanr(w[m],TRUE[m])[0]:+.2f})" for w in W.values()))
