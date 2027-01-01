"""Third model, line frozen after Pleias: K1 = K0 * r_kind, r = geometric mean of K1/K0 on Q06 and Pleias"""
import fit,numpy as np,sys
KD=[k for k in fit.KD if k!="product"]; q,p,s=fit.read("q"),fit.read("p"),fit.read("s"); Jq,Jp=np.load("jt_q.npz"),np.load("jt_p.npz"); fp=fit.pred(s); out={}
for k in KD:
    r=(float(Jq[k+"_all"])/q[k]["K0"]*float(Jp[k+"_all"])/p[k]["K0"])**.5; c=(float(Jq[k+"_all"])/q[k]["S"]*float(Jp[k+"_all"])/p[k]["S"])**.5; out[k]=(r*s[k]["K0"],c*s[k]["S"],fp[k]); 
    print(f"{k:8s} S' {s[k]['S']:.4f} K0 {s[k]['K0']:.3f} r {r:.3f} | LINE K0 r {out[k][0]:.4f} | rival A, joint/S' of the two models {out[k][1]:.4f} | rival B, two-factor fit {out[k][2]:.4f}")
if len(sys.argv)>1:
    j=np.load("jt_s.npz"); M={k:float(j[k+"_all"]) for k in KD}; B=["rdel","gaus","rdelr","gausr"]
    for k in KD: print(f"{k:8s} measured {M[k]:.4f} over S' {M[k]/s[k]['S']:.3f} K1/K0 {M[k]/s[k]['K0']:.3f} | line, A, B:",*[f"{100*(v/M[k]-1):+.1f}%" for v in out[k]])
    for i,n in enumerate(("line","rival A","rival B")): print(n,"blind four: order",sorted(B,key=lambda k:out[k][i])==sorted(B,key=lambda k:M[k]),"outside 10%",sum(abs(out[k][i]/M[k]-1)>.1 for k in B),"mean abs %.1f%%"%(100*np.mean([abs(out[k][i]/M[k]-1) for k in B])))
    print("measured order",sorted(B,key=lambda k:M[k]))
