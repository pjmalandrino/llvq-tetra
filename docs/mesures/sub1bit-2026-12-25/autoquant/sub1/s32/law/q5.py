"""Question 5: the table each price would choose, judged by the others; ceiling of the menu; edges; stability. CPU, exact solver of prices/solve.py (imported)."""
import sys; from data import *
sys.dont_write_bytecode=True; sys.path.insert(0,str(S/"prices")); import types
solve=types.ModuleType("solve"); solve.__file__=str(S/"prices/solve.py"); _src=Path(solve.__file__).read_text(); assert _src.count("[sys.argv[1]]()")==1
exec(compile("\n".join(q for q in _src.splitlines() if "[sys.argv[1]]()" not in q),"solve","exec"),solve.__dict__)   # its last line runs a stage and writes: left out
b,k,g=x_values(); TRUE=(b[:,0:1]-k[:,0]).mean(0); GX=g.mean(0); t=np.sqrt(r); c=sh[:,None]; room=O["cap_bits"]-O["fixed_bits"]
solve_=lambda P:solve.knap(np.nan_to_num(P-P[I,h][:,None],nan=0),SIZE,NLEV,room,h)
rho=SL["R"].sum()/sh.sum(); rhoL=2*np.load(S/"prices/L.npz")["KP"].mean()/sh.sum()
def colin(w,cv): w=np.asarray(w)[:,None]; cv=np.asarray(cv)[:,None]; return -(w*(1-t)-cv*(1-t)**2)
Q={"S1":PR["S1"],"R":PR["R"],"L":PR["L"],"REP":PR["REP"],"M2R":colin(fl(SL["R"]),sh),"M2X":colin(GX,np.maximum(GX-TRUE,0)),"M2REP":colin(fl(SL["REP"]),sh),"M2S":colin(rho*sh,sh)}
print(f"rho = sum R / sum S1 = {rho:.3f} (train, uses the assembled model); from Lost Response's own KL, 2 KP / sum S1 = {rhoL:.3f}. rho = 2 gives back S1 exactly")
Y=np.array([real(a,"F").mean() for a in ARMS]); al={}
for n,P in Q.items():
    v=np.array([gains(P,LEV[a]).sum() for a in ARMS]); al[n]=(v@Y)/(v@v); print(f"  {n:6} predicted "+" ".join(f"{q:+.3f}" for q in v)+f" | as is rms {np.sqrt(np.mean((v-Y)**2)):.4f} | scale on F {al[n]:.2f} rms {np.sqrt(np.mean((Y-al[n]*v)**2)):.4f} rho {spearmanr(v,Y)[0]:+.2f} | best built arm by it: {ARMS[v.argmax()]}")
T={n:solve_(P) for n,P in Q.items()}; T["S3ROB*"]=LEV["S3ROB"]; T["S2*"]=LEV["S2"]
assert (T["R"]==LEV["S2"]).all() and (T["L"]==LEV["S3"]).all() and (T["S1"]==lev(S/"prices/alloc_S1.json")).all()
print("\nTABLES (row) UNDER PRICES (column): share of the column's best gain; then scale x own best = KL on F if the price were right with its F scale (fitted on F, no winner's curse taken off)")
J=list(Q); print("        "+"".join(f"{n:>8}" for n in J)+"   moved  vs S3ROB  vs S2")
for n,x in T.items(): print(f"{n:8}"+"".join(f"{gains(Q[p],x).sum()/gains(Q[p],T[p]).sum():8.3f}" for p in J)+f"   {(x!=h).sum():5d} {(x!=LEV['S3ROB']).sum():6d} {(x!=LEV['S2']).sum():6d}")
hk=E["HAND"]["F_kl"].mean(); print("ceiling on F by price:"," ".join(f"{n} {hk-al[n]*gains(Q[n],T[n]).sum():.4f}" for n in J))
print("\nEDGES of the menu under S1 (exact optimum)"); x=T["S1"]; e=[]
for q in range(3):
    m=KIND==q; print(f"  {KINDS[q]}: at the lowest level {(x[m]==0).sum()}, at the highest {(x[m]==NLEV[m]-1).sum()} of 28")
# shadow price: gain a Mbit at the frontier, by solving with a slightly larger room
for n in ("S1","R","M2S"):
    a=[-(np.nan_to_num(Q[n])[I,(xx:=solve.knap(np.nan_to_num(Q[n]-Q[n][I,h][:,None],nan=0),SIZE,NLEV,room+d,h))]-Q[n][I,h]).sum() for d in(-6e6,0,6e6)]; print(f"  {n}: shadow price {(a[2]-a[0])/12*1e3:.3f} e-3 nat a Mbit",[round(q,4) for q in a])
ss=lambda i,j,l:(s[i,j]-s[i,l])/((SIZE[i,l]-SIZE[i,j])/1e6)*1e3
print("  S1, e-3 nat a Mbit on the last step: MLP 1848->2280",{int(BLK[i]):round(ss(i,2,3),2) for i in I[KIND==2]}); print("  v+o 600->720",{int(BLK[i]):round(ss(i,2,3),2) for i in I[KIND==1]}); print("  q+k 240->336 (what a step BELOW 240 would cost at least)",{int(BLK[i]):round(ss(i,0,1),2) for i in I[KIND==0]})
print("\nSTABILITY: 40 resamplings of the 16 price windows, groups changed (median) and share of S1's best gain kept"); rng=np.random.default_rng(0)
for n in ("S1","M2S"):
    ch=[]
    for _ in range(40):
        w=rng.integers(0,16,16); s2=np.where(ok,np.nan_to_num(KL)[:,:,w].mean(2),np.nan); sh2=s2[I,h]; tt=np.sqrt(s2/sh2[:,None]); P=s2 if n=="S1" else -(rho*sh2[:,None]*(1-tt)-sh2[:,None]*(1-tt)**2); xx=solve_(P); ch.append(((xx!=T[n]).sum(),gains(PR["S1"],xx).sum()/gains(PR["S1"],T["S1"]).sum()))
    print(" ",n,np.median(ch,0).round(3),np.min(ch,0)[1].round(3))
for n in T:
    if n in("S1","M2S","M2R"): (Path(__file__).parent/f"table_{n}.json").write_text(json.dumps(solve.table(T[n]),indent=0)); print(n,used(T[n])); [print("   ",kk,[row[kk] for row in solve.table(T[n])]) for kk in("q","c","n")]
