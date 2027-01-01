"""Two checks for the report: order of S1 and R on separated pairs by lot; curvature models on C4 and V20 as they are."""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open("q5.py").read())
rng=np.random.default_rng(0)
for lot in("F","V20","C4"):
    A=[a for a in ARMS if real(a,lot) is not None]; bad={p:[] for p in Q}; n=0
    for i,a in enumerate(A):
        for d_ in A[:i]:
            d=real(a,lot)-real(d_,lot); ix=rng.integers(0,len(d),(5000,len(d))); lo,hi=np.percentile(d[ix].mean(1),[2.5,97.5])
            if lo*hi<=0: continue
            n+=1
            for p in Q:
                if (gains(Q[p],LEV[a]).sum()-gains(Q[p],LEV[d_]).sum())*d.mean()<0: bad[p].append(f"{a}/{d_}")
    print(lot,"separated pairs",n,"wrong:",{p:v for p,v in bad.items()})
y=np.array([real(a,"F").mean() for a in ARMS]); v=np.array([gains(Q["S1"],LEV[a]).sum() for a in ARMS])
print("S1 table on F by each price with its F scale:",{n:round(float(hk-al[n]*gains(Q[n],T["S1"]).sum()),4) for n in Q}); print("S3ROB, same:",{n:round(float(hk-al[n]*gains(Q[n],LEV["S3ROB"]).sum()),4) for n in Q},"measured .8472")
