"""Part 2: is final a function of Z0 at all? near-replicate pairs (Z0 within 2 %), and the amplitude test of the Koenigs reading"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open("forms.py").read())
lab=[(k[:14],z,y) for k,v in G.items() for z,y in v]; D=[]
for i in range(len(lab)):
    for j in range(i):
        a,b=lab[i],lab[j]
        if abs(ln(a[1]/b[1]))<.02: d=ln(a[2]/b[2])-.88*ln(a[1]/b[1]); D.append(d); print(a[0],round(a[1],3),"|",b[0],round(b[1],3),"| final gap at equal Z0 (slope .88 taken out) %+.1f %%"%(100*d))
D=np.array(D); print("pairs",len(D),"rms gap",100*np.sqrt((D**2).mean()),"-> pure error sd",100*np.sqrt((D**2).mean()/2),"worst",100*abs(D).max())
t2=np.array([.25,.5,.75,1.])**2; K=np.array([.11,.496,1.1606,2.2419]); f=lambda x:np.exp(np.interp(ln(x),ln(t2),ln(K)))
print("amplitude scan (theory/tscan.log): ratio K(rho x)/K(x), rho=1/1.12:",[(round(k,2),round(f(x/1.12)/k,3)) for x,k in zip(t2[1:],K[1:])],"measured final/Z0 at 0.60 1.06 2.08: .814 .758 .682")
