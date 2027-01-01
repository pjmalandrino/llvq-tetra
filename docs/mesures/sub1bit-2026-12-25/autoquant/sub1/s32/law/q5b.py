"""Question 5, continued: (a) maximin tables over the isolated and the in-place price; (b) the menu widened at its three binding edges, S1 curve EXTRAPOLATED (estimated)."""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open("q5.py").read())
from scipy.optimize import milp,Bounds,LinearConstraint
def maximin(names):
    i,j=np.where(ok); n=len(i); G=[(Q[p][I,h][:,None]-Q[p])/gains(Q[p],T[p]).sum() for p in names]; pay=np.vstack([np.r_[g_[i,j],-1.] for g_ in G]); one=np.c_[(I[:,None]==i[None]).astype(float),np.zeros(84)]
    o=milp(np.r_[np.zeros(n),-1.],integrality=np.r_[np.ones(n),0],bounds=Bounds(np.zeros(n+1),np.ones(n+1)),constraints=[LinearConstraint(one,1,1),LinearConstraint(np.r_[SIZE[i,j],0.],-np.inf,room),LinearConstraint(pay,0,np.inf)],options=dict(mip_rel_gap=1e-6,time_limit=60)); assert o.success,o.message
    return j[o.x[:-1]>.5]
B={"S1+R":maximin(["S1","R"]),"S1+M2X":maximin(["S1","M2X"]),"S1+R+REP":maximin(["S1","R","REP"]),"S1+L+REP":maximin(["S1","L","REP"])}; assert (B["S1+L+REP"]==LEV["S3ROB"]).all(); print("agent 2's table comes back from S1+L+REP: yes")
print("\n(a) share of each price's best gain; then gain on F by S1, R, M2X, each with its F scale (FITTED ON F)")
db=(SIZE-SIZE[I,h][:,None])/1e6
for n,x in (B|{"S1":T["S1"],"S2*":LEV["S2"]}).items():
    print(f" {n:10}"+" ".join(f"{p} {gains(Q[p],x).sum()/gains(Q[p],T[p]).sum():.3f}" for p in("S1","R","L","REP","M2X"))+" | F KL by "+" ".join(f"{p} {hk-al[p]*gains(Q[p],x).sum():.4f}" for p in("S1","R","M2X"))+f" | bits {used(x)} | v+o 18-27 {db[I,x][(KIND==1)&(BLK>=18)].sum():+.1f} Mbit, all v+o {db[I,x][KIND==1].sum():+.1f} | vs S3ROB {(x!=LEV['S3ROB']).sum()} vs S2 {(x!=LEV['S2']).sum()}")
x=B["S1+R"]; (Path("table_S1R.json")).write_text(json.dumps(solve.table(x),indent=0)); [print("   ",kk,[row[kk] for row in solve.table(x)]) for kk in("q","c","n")]
print("   window resampling, S1+R not repeated (MILP); the two prices' own stability is 7 to 8 groups")
# (b)
w=lambda v:48*-(-v//24); bq=lambda q_,k_:q_*w(1024)+2048*w(q_)+16*(q_+2048)+64+k_*w(1024)+1024*w(k_)+16*(k_+1024)+64
bv=lambda c_,L:c_*w(1024)+16*c_+32+(1024 if c_<1024 else 0)+1024*w(2*c_)+16*(1024+2*c_)+32+(16*c_ if L>=3 else 0); bm=lambda n:2*(n*w(1024)+16*n+32)+1024*w(n)+16*1024+32+(12*n if n<3072 else 0)
for L in(0,5):
    assert bq(240,168)==SIZE[3*L,0] and bq(480,336)==SIZE[3*L,2] and bm(1128)==SIZE[3*L+2,0] and bm(2280)==SIZE[3*L+2,3]; d0=bv(360,L)-SIZE[3*L+1,0]; assert all(bv(c_,L)-d0==SIZE[3*L+1,j] for j,c_ in enumerate((360,480,600,720)))
new={"qk":[(192,144),(144,96)],"vo":[840,960],"mlp":[744,2664,3048]}; num=[(240,336,480),(360,480,600,720),(1128,1464,1848,2280)]
NEW=max(len(v) for v in new.values()); s2=np.c_[np.nan_to_num(s),np.zeros((84,NEW))]; z2=np.c_[np.where(ok,SIZE,0),np.zeros((84,NEW),int)]; n2=NLEV.copy(); nm2=[]
for i in I:
    q=KIND[i]; L=BLK[i]; lv=list(num[q]); y_=np.log(s[i,:NLEV[i]])
    for v in new[KINDS[q]]:
        a=v[0] if q==0 else v; lo=a<lv[0]; p,u=(0,1) if lo else (NLEV[i]-2,NLEV[i]-1); est=np.exp(y_[p]+(y_[u]-y_[p])*(a-lv[p])/(lv[u]-lv[p])); s2[i,n2[i]]=est
        z2[i,n2[i]]=bq(*v) if q==0 else bv(v,L)-(bv(360,L)-SIZE[i,0]) if q==1 else bm(v); n2[i]+=1
def go(allow):
    P=s2.copy()
    for i in I:
        for j in range(NLEV[i],n2[i]):
            if not allow(i,j): P[i,j]=9.
    x=solve.knap(P,z2,n2,room,h); return x,(sh-P[I,x]).sum()
print("\n(b) WIDER MENU, S1 price, new levels by log-linear extension of the last two measured levels (ESTIMATED), S1's gain and F KL with S1's F scale")
print("   isolated KL left at the top of the menu: 0 v+o at 720 %.4f (of %.4f at hand), 27 MLP at 2280 %.4f (%.4f), 26 MLP %.4f (%.4f), 0 MLP %.4f (%.4f)"%tuple(q for i in(1,83,80,2) for q in(s[i,3],sh[i])))
for nm,f in {"menu as it is":lambda i,j:False,"+ v+o of block 0 at 840, 960":lambda i,j:i==1,"+ MLP 26, 27 at 2664, 3048":lambda i,j:i in(80,83) and j>4,"+ both":lambda i,j:i==1 or(i in(80,83) and j>4),"+ q+k at 192/144, 144/96":lambda i,j:KIND[i]==0,"+ all of these":lambda i,j:KIND[i]==0 or i==1 or(i in(80,83) and j>4),"+ every new level everywhere":lambda i,j:True}.items():
    x,gn=go(f); nw=[f"{BLK[i]}{KINDS[KIND[i]]}:{new[KINDS[KIND[i]]][x[i]-NLEV[i]]}" for i in I if x[i]>=NLEV[i]]; print(f"   {nm:32} S1 gain {gn:.4f}  F KL {hk-al['S1']*gn:.4f}  new levels used {len(nw)}: {nw[:12]}")
