"""Prediction E. theory2/pair_*.npy: columns c0,k0(6 windows) | attn cb,ca,kl before(6),after(6) | prev-mlp the same. tau = theory4b/readable_*.npy (linear in the stream after the group)."""
import numpy as np
sp=lambda a,b:np.corrcoef(np.argsort(np.argsort(a)),np.argsort(np.argsort(b)))[0,1]
for w in "qs":
    P=np.load(f"../theory2/pair_{w}.npy"); t=np.load(f"../theory4b/readable_{w}.npy")[:,3]; n=len(P); c0=P[:,0]; k0=P[:,1:7].mean(1)
    for nm,o,tt in (("attn (repaired by its own block's down)",7,t[::2]),("mlp of the block before (repaired by the next down)",21,np.r_[np.nan,t[1::2][:-1]])):
        b=P[:,o]-c0; a=P[:,o+1]-c0; kb=P[:,o+2:o+8].mean(1)-k0; ka=P[:,o+8:o+14].mean(1)-k0; l2=1-a/b; kk=1-ka/kb; ok=np.isfinite(kk)&(kb>.004)
        print(w,nm,"groups",ok.sum(),f"| spearman(tau, L2 share repaired) {sp(tt[ok],l2[ok]):.2f}, (tau, KL share) {sp(tt[ok],kk[ok]):.2f}, (L2 share, KL share) {sp(l2[ok],kk[ok]):.2f} | medians tau {np.median(tt[ok]):.2f} L2 {np.median(l2[ok]):.2f} KL {np.median(kk[ok]):.2f} | loss-weighted KL share {1-ka[ok].sum()/kb[ok].sum():.2f}")
        print("   block:tau,L2,KL ",[(int(i),*np.round((tt[i],l2[i],kk[i]),2).tolist()) for i in np.flatnonzero(ok)[:8]])
