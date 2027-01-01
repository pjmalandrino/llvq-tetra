"""True fall of the assembled HAND when one group is put back, all 84 groups, price windows 0..NP-1, CPU. Gate: block 5 q+k -.00195, block 9 q+k -.00006 on windows 0-3 (prices/RESULT.md)."""
from m2 import *
NP=int(sys.argv[1]); X=torch.from_numpy(pr[:NP]); REF=refs(X); install(); H=codes_hand(); D=np.full((NB,3,NP),np.nan); K0=np.zeros(NP)
for i in range(NP):
    tr=[]; K0[i]=kl1(run(H,emb(X[i:i+1]),0,tr),REF[i])
    for L in range(NB):
        for q,g in enumerate(KINDS):
            w=list(H); w[L]={**H[L],**pick(ORIG[L],g)}; D[L,q,i]=K0[i]-kl1(run(w,tr[L],L),REF[i])
    np.savez(OUTD/"falls.npz",D=D,K0=K0); say("window",i,"K",K0[i],"sum falls",D[...,i].sum(0))
print("gate: block 5 qk",D[5,0].mean(),"block 9 qk",D[9,0].mean())
