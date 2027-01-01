"""One number g on the coded answers, live, .970 container. HYPOTHESES-4.md. usage: gainlever.py <n_windows> > gainlever.out"""
import os,sys; os.environ.update(DEV="cpu",HF_HUB_OFFLINE="1",OMP_NUM_THREADS="2",VECLIB_MAXIMUM_THREADS="2",OPENBLAS_NUM_THREADS="2"); sys.dont_write_bytecode=True
import numpy as np; from cross import *
L,X,setup=load("hand"); torch.set_num_threads(2); R={}
for w in range(int(sys.argv[1])):
    calm(); c,net,e,Fs=setup(X[w]); H=c["H"]
    for who,sel in (("all",(0,1)),("mlp",(1,)),("att",(0,))):
        for g in (1.,.9,.95,1.05,1.1,1.2) if who=="all" else (.9,1.1):
            calm(); h=H[1]
            for k in range(1,net.N): y=net.raw(1,k,h); h=net.fix(h+(g*y if k%2 in sel else y),k)
            v=kl(net,c,h).mean(); R.setdefault((who,g),[]).append(v); say("window",w,who,g,f"{v:.4f}")
b=np.array(R["all",1.]); [print(f"{k[0]} g {k[1]}: {np.mean(v):.4f}, {100*(np.mean(v)/b.mean()-1):+.1f} % ; by window {np.round(100*(np.array(v)/b-1),1).tolist()}") for k,v in R.items()]
