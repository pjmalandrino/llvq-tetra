"""Products-everywhere sums from maps already on disk; bias of 0.72; proportional null for the L/N split."""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('audit.py').read())
for k in one:
    a,f,_=P[k]
    try:
        s,a0,mx=S(a,f,"product"); s1,a1,_=S(a,f)
        print(f"{k}: products S {s:.3f} A0 {a0:.4f} max {mx:.3f} rule {.94*(s-a0):.3f} ; x0.813 (ratio seen on Q06 products) {.8133*(s-a0):.3f} ; neurons S-A0 {s1-a1:.3f}")
    except Exception as x: print(k,repr(x))
c=[D[k][2]/(D[k][0]-D[k][1]) for k in one]; m=sum(c)/5; print("c at 1.0:",[round(x,3) for x in c],"mean %.3f sd %.3f"%(m,(sum((x-m)**2 for x in c)/4)**.5))
z=[k for k in one if k!="SM 1.0"]; r=[fin[k]/D[k][2] for k in z]; print("zero-step-route ratios",z,[round(x,3) for x in r],"mean %.3f"%(sum(r)/4))
for k in z: s,a0,_=D[k]; print(k,"final over 0.72*0.94*(S-A0): %+.1f%%"%(100*(fin[k]/(.72*.94*(s-a0))-1)))
print("split: 1.7B L falls %.0f%% N falls %.0f%% ; proportional null N share %.0f%%"%(100*.024/.174,100*.218/.852,100*.852/1.026))
print("split: CN_s0 L falls %.0f%% N falls %.0f%% ; proportional null N share %.0f%%"%(100*.022/.141,100*.293/.875,100*.875/1.016))
