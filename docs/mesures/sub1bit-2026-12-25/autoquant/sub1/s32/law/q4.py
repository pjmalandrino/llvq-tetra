"""Question 4: top-1 against KL; is there a quantity of the table that explains what KL does not?"""
from data import *
db=lambda x:(SIZE[I,x]-SIZE[I,h])/1e6
F={"v+o blocks 18-27 (PRIMARY)":lambda x:db(x)[(KIND==1)&(BLK>=18)].sum(),"v+o all (SECONDARY)":lambda x:db(x)[KIND==1].sum(),"all bits 18-27":lambda x:db(x)[BLK>=18].sum(),"MLP all":lambda x:db(x)[KIND==2].sum(),"MLP 18-27":lambda x:db(x)[(KIND==2)&(BLK>=18)].sum(),"v+o block 27":lambda x:db(x)[82],"MLP 27":lambda x:db(x)[83],"bits 0-6":lambda x:db(x)[BLK<7].sum(),
 "R gain on v+o":lambda x:gains(PR["R"],x)[KIND==1].sum(),"R gain":lambda x:gains(PR["R"],x).sum(),"S1 gain":lambda x:gains(PR["S1"],x).sum(),"L gain":lambda x:gains(PR["L"],x).sum(),"REP gain":lambda x:gains(PR["REP"],x).sum()}
V={n:np.array([f(LEV[a]) for a in ARMS]) for n,f in F.items()}
print("quantity of the table, Mbit against HAND or nat"); [print(f"  {n:28}"+" ".join(f"{a}:{q:+.2f}" for a,q in zip(ARMS,v))) for n,v in V.items()]
rng=np.random.default_rng(0)
for lot in ("F","V20","C4"):
    A=[a for a in ARMS if real(a,lot) is not None]; K=np.array([real(a,lot).mean() for a in A]); T=np.array([real(a,lot,"top1").mean() for a in A]); m=[ARMS.index(a) for a in A]
    al=(K@T)/(K@K); res=T-al*K; print(f"\n{lot}: rho top-1 with KL gain {spearmanr(K,T)[0]:+.2f} ({len(A)} arms); one scale {al:.1f} points a nat; left over",dict(zip(A,res.round(2))))
    for n,v in V.items(): print(f"   {n:28} rho with top-1 {spearmanr(v[m],T)[0]:+.2f}, with KL {spearmanr(v[m],K)[0]:+.2f}, with the left over {spearmanr(v[m],res)[0]:+.2f}")
    for a,c in (("S2","S3ROB"),("S2","S3"),("S2vo","PAIRvo"),("S3ROB","S3")):
        if a in A and c in A:
            d=real(a,lot,"top1")-real(c,lot,"top1"); ix=rng.integers(0,len(d),(5000,len(d))); lo,hi=np.percentile(d[ix].mean(1),[2.5,97.5]); i,j=ARMS.index(a),ARMS.index(c)
            print(f"   pair {a}-{c}: top-1 {d.mean():+.2f} [{lo:+.2f},{hi:+.2f}]; right signs: "+", ".join(n for n,v in V.items() if (v[i]-v[j])*d.mean()>0))
print("\nPER WINDOW, inside an arm: Pearson of the KL gain with the top-1 gain; left over top-1 at equal KL gain between arms (window by window)")
for lot in ("F","C4"):
    for a in ARMS:
        if real(a,lot) is None: continue
        d,tp=real(a,lot),real(a,lot,"top1"); H1=100*E["HAND"][lot+"_top1"]; print(f"  {lot} {a:7} r {np.corrcoef(d,tp)[0,1]:+.2f}  slope {np.polyfit(d,tp,1)[0]:5.1f} points a nat, intercept {np.polyfit(d,tp,1)[1]:+.2f} | r of top-1 gain with HAND top-1 {np.corrcoef(H1,tp)[0,1]:+.2f}, HAND KL {np.corrcoef(E['HAND'][lot+'_kl'],tp)[0,1]:+.2f}")
print("\nTRAINED (L4): S2 minus HAND"); 
for st in ("","_g2048"):
    a,c=(np.load(S/f"train/eval-l4/{n}L4_s0{st}.npz") for n in("S2","HAND")); print("  after",st or "blocks",{l:(round(float((c[l+'_kl']-a[l+'_kl']).mean()),4),round(100*float((a[l+'_top1']-c[l+'_top1']).mean()),2)) for l in("F","V20","C4")}," points a nat F %.1f"%(100*(a['F_top1']-c['F_top1']).mean()/(c['F_kl']-a['F_kl']).mean()))
