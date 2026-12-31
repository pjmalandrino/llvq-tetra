from m2 import *
n=1; X=torch.from_numpy(pr[:n]); REF=refs(X); install(); K=np.load(P/"R.npz")["KH"]
H=codes_hand(); I=codes_iso(); say("loaded")
for L in (0,5,20,27):
    d=lambda t:float((H[L][t]-I[L][t]).norm()/I[L][t].norm()); print(L,{t:round(d(t),3) for t in PATHS})
t=time.perf_counter(); k=kl1(run(H,emb(X)),REF[0]); say("HAND window 0",k,"saved",K[0],"s",time.perf_counter()-t)
t=time.perf_counter(); say("ISO window 0",kl1(run(I,emb(X)),REF[0]),time.perf_counter()-t)
