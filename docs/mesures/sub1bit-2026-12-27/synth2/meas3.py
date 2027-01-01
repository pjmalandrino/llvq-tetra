"""AFTER the freeze of PREDICT-<net>-<arm>.md only. ONE assembled pass, then POST HOC the true memory in it (as memcheck.py). usage: meas.py q T|R kinds [known]"""
import sys; from bench3 import *
net=sys.argv[2]; kinds=sys.argv[3].split(",")
if len(sys.argv)<=4:
    for kd in kinds: frozen(f"PREDICT-{net}-{kd}.md")
else: assert net=="T" and all(k in KD for k in kinds)      # known 1-bit joints of point 162
setnet(net)
for kind in kinds:
    setkind(kind); P=torch.load(FD/f"v3_{net}_{kind}.pt",map_location=DEV); d,_=stream(); K=b.kl(b.H[N]+d[N]); M=[]
    for k in range(N):
        if b.amp[k]==0 or P[k]["Qp"] is None: continue
        o=P[k]; H=b.H[k]; g=b.H[k+1]-H; G=b.raw(b.org,k,H+d[k])-g; e0=fr(k)+g@o["Q"].T-o["b"]*H.norm(dim=-1,keepdim=True); e1=e0+ans(k,d[k])+G@o["Qp"].T; q=H.norm(dim=-1,keepdim=True); f=lambda x,y:float((x*y/q.square())[:,1:].sum()); a=G.square().sum(-1,keepdim=True)/g.square().sum(-1,keepdim=True); c=1/(1+o["lam"]*a); rho=(g*G).sum(-1,keepdim=True)/g.square().sum(-1,keepdim=True); E0=f(e0,e0)
        M.append([k,float(a[:,1:].median()),f(a*e0,e0)/E0,f(e0,e1)/E0,f(c*e0,e0)/E0,f(e1,e1)/E0,f((1+o["nu"]*a)*e0,e0)/E0,f((1+rho)*e0,e0)/E0])
    M=np.array(M); np.savez(SY/f"d/true_{net}_{kind}.npz",joint=K,rows=M,cols=np.array("k a_med a_w c_true c_law ratio_true ratio_law c_null".split())); m=lambda j,z:round(float(np.median(M[M[:,0]%2==z,j])),3); z=np.load(SY/f"d/pred_{net}_{kind}.npz")
    say("MEAS",net,kind,"joint",round(K,4),"| over measured: S'",round(float(z["S"])/K,3),"v1",round(float(z["v1"])/K,3),"v3",round(float(z["v3"].mean())/K,3),"| true c",m(3,0),m(3,1),"law c",m(4,0),m(4,1),"null",m(7,0),m(7,1),"energy true",m(5,0),m(5,1),"law",m(6,0),m(6,1),"a",m(1,0),m(1,1))
