"""Question 3 on saved arrays. (i) three checks of tonight; (ii) the seven assemblies of journal 153: does fall = R - c S (S isolated price) hold?"""
import numpy as np,glob,os
from scipy.stats import spearmanr
from a1 import r,s,l,K,KH,CK
print("Tonight, three checks (measured): fall D, R, S1, and (R-D)/S1, (R-D)/R")
for L,k,R,D in CK: L,k=int(L),int(k); print("  block",L,K[k],"R %.5f D %.5f S1 %.5f  (R-D)/S1 %.2f  R-S1 %.5f"%(R,D,s[L,k],(R-D)/s[L,k],R-s[L,k]))
print("Euler: sum R / KL: HAND %.3f"%(r.sum()/KH.mean()))
for f in sorted(glob.glob(os.path.expanduser("~/llvq-sub1bit-runs/langs/exp/adj_*.npz"))):
    z=np.load(f); R,D,S,J=z["R"],z["D"],z["s"],float(z["J"]); m=np.abs(D)>0; R,D,S=R[m],D[m],S[m]; ev=np.arange(len(R))%4<2; res=[]
    def score(p): return 1-((D-p)**2).sum()/((D-D.mean())**2).sum(),spearmanr(p,D)[0]
    def cv(cols):
        p=np.zeros(len(D))
        for tr in (ev,~ev): X=np.stack(cols,1); b=np.linalg.lstsq(X[tr],D[tr],rcond=None)[0]; p[~tr]=X[~tr]@b
        return p
    c=np.linalg.lstsq(S[:,None],R-D,rcond=None)[0][0]
    print(os.path.basename(f)[4:-4],"J %.3f sumR/J %.2f sumR/sumD %.2f sumD/J %.2f sumS/J %.2f (sumR-sumD)/sumS %.2f"%(J,R.sum()/J,R.sum()/D.sum(),D.sum()/J,S.sum()/J,(R.sum()-D.sum())/S.sum()),
      "| r(R-D,S) %.2f"%np.corrcoef(R-D,S)[0,1],"| R2,rank: R",np.round(score(R),2),"R-S",np.round(score(R-S),2),"cv aR",np.round(score(cv([R])),2),"cv aR-cS",np.round(score(cv([R,S])),2),"neg D",int((D<0).sum()),"neg R",int((R<0).sum()))
