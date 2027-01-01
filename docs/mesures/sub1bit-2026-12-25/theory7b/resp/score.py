from fit import *
p=read("p"); P=pred(p); j=np.load("jt_p.npz"); M={k:float(j[k+"_all"]) for k in KD}; E={}
for k in KD: r=kap(k)*p[k]["S"]; E[k]=(P[k]/M[k]-1,r/M[k]-1); print(f"{k:8s} measured {M[k]:.4f} over S' {M[k]/p[k]['S']:.3f} | probe {P[k]:.4f} {100*E[k][0]:+.1f}% | rival {r:.4f} {100*E[k][1]:+.1f}% | K0/S {p[k]['K0']/p[k]['S']:.2f} K1/K0 {M[k]/p[k]['K0']:.3f} quarter {p[k]['q']:.3f}")
for nm,s in (("brief","neurons product rdel gaus".split()),("blind","rdel gaus rdelr gausr".split()),("all seven",KD)):
    o=lambda D:sorted(s,key=lambda k:D[k]); r={k:kap(k)*p[k]["S"] for k in s}; print(nm,"measured order",o(M),"| probe",o(P),o(P)==o(M),"| rival",o(r)==o(M),"| outside 10%: probe",sum(abs(E[k][0])>.1 for k in s),"rival",sum(abs(E[k][1])>.1 for k in s),"| mean abs error probe %.1f%% rival %.1f%%"%tuple(100*np.mean([abs(E[k][i]) for k in s]) for i in (0,1)))
z=[M[k]/p[k]["S"] for k in KD]
for nm,f in (("c1",lambda k:p[k]["c1"]),("|c1|",lambda k:abs(p[k]["c1"])),("rho",lambda k:p[k]["rho"]),("J",lambda k:p[k]["J"]),("quarter",lambda k:p[k]["q"]),("probe/S",lambda k:P[k]/p[k]["S"]),("Q06 ratio",kap)): print("Spearman",nm,round(spearmanr([f(k) for k in KD],z)[0],3))
