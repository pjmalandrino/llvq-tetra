"""Reads lr_16_4.npz: Lost Response on its own object against that object's assembled truth (4 price windows, CPU)."""
import numpy as np,sys
from a1 import R,L,S,KH,KP,sp,K
z=np.load(sys.argv[1] if len(sys.argv)>1 else "lr_16_4.npz"); n=z["ISO_LR_K"].shape[0]; m=lambda k:z[k].mean(-1 if k.endswith("_V") else 0)
print("KL on the same windows: saved HAND %.4f, saved LR %.4f"%(KH[:n].mean(),KP[:n].mean()))
r4,l4=R[:,:,:n].mean(2),L[:,:,:n].mean(2); print("gate: my REAL HAND R against saved R: rel rms %.4f"%np.sqrt(((m("HAND_REAL_V")-r4)**2).sum()/(r4**2).sum()))
def cmp(a,b,n): 
    e=np.sqrt(((a-b)**2).sum()/(b**2).sum()); print("  %-34s sum %.3f / %.3f rel rms %.2f rank all %.2f in kind %s; blocks 3-27: rel rms %.2f in kind %s"%(n,a.sum(),b.sum(),e,sp(a,b),[round(sp(a[:,k],b[:,k]),2) for k in range(3)],np.sqrt(((a[3:]-b[3:])**2).sum()/(b[3:]**2).sum()),[round(sp(a[3:,k],b[3:,k]),2) for k in range(3)]))
cmp(l4,r4,"saved L vs R(HAND)")
for c in ("ISO","HAND","REP"):
    print(c,"KL LR %.4f real %.4f ratio %.3f"%(z[c+"_LR_K"].mean(),z[c+"_REAL_K"].mean(),z[c+"_LR_K"].mean()/z[c+"_REAL_K"].mean())); cmp(m(c+"_LR_V"),m(c+"_REAL_V"),f"L({c}) vs R({c})"); cmp(m(c+"_LR_V"),r4,f"L({c}) vs R(HAND)")
cmp(m("ISO_REAL_V"),r4,"R(ISO) vs R(HAND)")
print("relative error energy of the stream entering block k (tokens 1 on): real / LR"); 
for i in range(27): print("  ",i+1," ".join("%s %.3f/%.3f"%(c,z[c+"_REAL_dr"].mean(0)[i],z[c+"_LR_dr"].mean(0)[i]) for c in ("ISO","HAND","REP")))
for c in ("ISO","HAND"):
    a,b=m(c+"_LR_V"),m(c+"_REAL_V"); print(c,"L - R by 4 blocks",[round((a-b)[i:i+4].sum(),3) for i in range(0,28,4)],"block 0",np.round(a[0],3),np.round(b[0],3),"block 27",np.round(a[27],3),np.round(b[27],3))
