"""lam_arm and RMS of c around curves, group level. usage: lamarm.py net:kind ...   numpy only"""
import sys,numpy as np; from pathlib import Path
S=Path(__file__).parent; LGr=np.geomspace(.02,50,400)
def rows(net,kind,disp=(0,),lo=.02,hi=2.,j=4):
    z=np.load(S/f"d/mem_{net}_{kind}.npz"); r=z["rows"]; return r[np.isin(r[:,1],disp)&(r[:,j]>=lo)&(r[:,j]<=hi)]
def fit(a,c): E=((1/(1+LGr[:,None]*a)-c)**2).mean(1); i=E.argmin(); return LGr[i],E[i]**.5
if __name__=="__main__":
    al=[]
    for x in sys.argv[1:]:
        n,k=x.split(":"); out=[]
        for nm,d in (("own",(0,)),("common",(1,)),("iso",(2,))):
            r=rows(n,k,d)
            if len(r)<5: continue
            l,e=fit(r[:,4],r[:,5]); lA,_=fit(r[r[:,0]%2==0][:,4],r[r[:,0]%2==0][:,5]); lM,_=fit(r[r[:,0]%2==1][:,4],r[r[:,0]%2==1][:,5]); ln,en=fit(r[:,4],r[:,7]); h,_=fit(r[:,4],r[:,6])
            out.append(f"{nm}: n {len(r)} lam {l:.2f} (attn {lA:.2f} mlp {lM:.2f}; held-out quarter {h:.2f}) rms {e:.3f} | null 1+rho: lam {ln:.2f}, rms of c-null {np.sqrt(((r[:,5]-r[:,7])**2).mean()):.3f}")
            if nm=="own": al.append((x,r[:,4],r[:,5],l))
        r=np.load(S/f"d/mem_{n}_{k}.npz")["rows"]; o=r[(r[:,1]==0)&(r[:,2]==1)]; print(x,f"| own x1: a_med range {o[:,3].min():.3f} to {o[:,3].max():.3f} median {np.median(o[:,3]):.3f}; a_w median {np.median(o[:,4]):.3f}; c median {np.median(o[:,5]):.3f}; static_Q c median {np.median(o[:,13]):.3f}"); [print("   ",q) for q in out]
        for lo,hi in ((.02,.05),(.05,.1),(.1,.2),(.2,.4),(.4,.8),(.8,1.6)):
            q=rows(n,k,(0,),lo,hi)
            if len(q): print(f"      a in {lo}-{hi}: n {len(q)} c {np.median(q[:,5]):.3f} [{np.percentile(q[:,5],25):.3f},{np.percentile(q[:,5],75):.3f}] null {np.median(q[:,7]):.3f} energy {np.median(q[:,8]):.2f}")
    if len(al)>1:
        a=np.concatenate([x[1] for x in al]); c=np.concatenate([x[2] for x in al]); l,e=fit(a,c); L=[x[3] for x in al]; print(f"pooled lam {l:.2f} rms {e:.3f}; max/min of lam_arm {max(L)/min(L):.2f}")
