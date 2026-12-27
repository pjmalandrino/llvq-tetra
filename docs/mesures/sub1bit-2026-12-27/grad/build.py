"""3-bit coders on every group but block 0's attention: r3 rounding, g3 GPTQ (clean stream, independent Hessians, 128 x 256 train tokens). Also checks the forward: clean loss."""
from glib import *
t0=time.time(); h=W["model.embed_tokens.weight"][XC]; out={}
with torch.no_grad():
    for k in range(2*NB):
        w=[W[n] for n in names(k)]; Hy=Hu=0; g=[]
        for i in range(0,len(h),32):
            tap=[]; g.append(F(k,h[i:i+32],w,tap)); y,u=(a.reshape(-1,a.shape[-1]) for a in tap); Hy=Hy+y.T@y; Hu=Hu+u.T@u
        if k>0:
            m=len(w)-1; q=gptq3(torch.cat(w[:m]),Hy).split([len(a) for a in w[:m]]); qs=list(q)+[gptq3(w[m],Hu)]
            out[k]=dict(r3=[r3(a) for a in w],g3=[a.clone() for a in qs],Hy=Hy/ (len(h)*T))
        h=h+torch.cat(g)
        if k%8==1: print(k,round(time.time()-t0),flush=True)
    z=rms(h,W["model.norm.weight"])[:8,:-1]@W["model.embed_tokens.weight"].T; print("clean loss",torch.nn.functional.cross_entropy(z.reshape(-1,z.shape[-1]),XC[:8,1:].reshape(-1)))
torch.save(out,"coders.pt"); print("done",round(time.time()-t0))
