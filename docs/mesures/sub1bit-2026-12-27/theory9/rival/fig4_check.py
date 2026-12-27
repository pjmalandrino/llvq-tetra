"""Consistency of the numbers read in the vector paths of their figure 4 (fig4_digitised.csv). numpy only.
Panel c plots (Rhat_l, R_l) for l = 1..L-1, so Q_l = Rhat_(l+1) - G_l Rhat_l is recovered for l = 1..L-2 (computed by us, not printed by them), and D_l = R_(l+1) - G_l R_l - Q_l."""
import csv,numpy as np
from pathlib import Path
rows=list(csv.DictReader(open(Path(__file__).with_name("fig4_digitised.csv")))); BAR={"0.6B":[(805.252445,818.865902),(805.912394,815.03564),(788.33524,808.802587)],"1.7B":[(796.785349,817.343625),(793.567288,809.292631),(794.497326,811.542771)],"4B":[(783.095394,818.765133),(817.724714,820.916132),(812.77677,820.618916)],"8B":[(775.140584,819.25281),(816.238111,820.649119),(815.514256,820.590096)],"14B":[(763.76699,819.178852),(807.821971,819.286309),(811.352508,819.513494)]}
Y0,Y1=633.99254,822.330009; al=[]
for m in BAR:
    a=np.array([[float(r[k]) for k in ("G_l_global","Rhat_global","R_observed_global")] for r in rows if r["model"]==m]); G,H,R=a.T; Q=H[1:]-G[:-1]*H[:-1]; P=G[:-1]*R[:-1]; D=R[1:]-P-Q; e=H/R; al.append((H,R))
    sh=[((p-Y0)/(Y1-Y0),(s-p)/(Y1-Y0),(Y1-s)/(Y1-Y0)) for p,s in BAR[m]]; L=len(G)+1; clip=G>=1.999
    print(f"{m}: L {L}; Q recovered min {Q[~clip[:-1]].min():.2e}; Rhat/R min {e.min():.3f} max {e.max():.3f} last {e[-1]:.3f}; log-R2 {1-np.square(np.log(H/R)).sum()/np.square(np.log(R)-np.log(R).mean()).sum():.4f}; clipped gains {clip.sum()}")
    print("   shares P, Q, I by third (panel a):",[tuple(round(x,3) for x in s) for s in sh],"energy ratio I/Q:",[round(s[2]/s[1],2) for s in sh])
    if not clip.any():
        t=np.minimum(3*np.arange(1,L-1)//L,2); print("   mean Q/(P+Q) by third, l = 1..L-2, recovered:",[round(float((Q/(P+Q))[t==i].mean()),3) for i in range(3)],"panel a:",[round(s[1]/(s[0]+s[1]),3) for s in sh],"| median D/R",round(float(np.median(D/R[1:])),4),"range",np.round([(D/R[1:]).min(),(D/R[1:]).max()],3)," median D/Q",round(float(np.median(D/Q)),2))
        n=R[0]*np.r_[1,np.cumprod(G[:-1])]; print("   gains alone, no source after block 0: ratio to R at the last point",round(n[-1]/R[-1],3),"; sources alone (G = 1):",round((R[0]+Q.sum())/R[-1],3))
H=np.concatenate([x for x,_ in al]); R=np.concatenate([x for _,x in al]); l=np.log(R); print("pooled log-R2 to the line y = x",round(1-np.square(np.log(H)-l).sum()/np.square(l-l.mean()).sum(),4),"mean abs log error",round(float(np.abs(np.log(H/R)).mean()),3))
