"""How much is a confidence correction if the confidence may depend on the token? From saved states st_<w>_<name>.npz.
Table per token of label loss and KL to the original over a grid of scales tau. global: one tau. binned: one tau per decile group (6 bins) of the compressed model's OWN entropy (usable at inference), two-fold.
oracle: best tau a token by the KL to the ORIGINAL (needs the teacher, an upper bound for any temperature policy). usage: pert.py q name..."""
from an import *
w=sys.argv[1]; m=start(w); E=m.embed_tokens.weight.data; TA=torch.tensor([.1,.2,.3,.4,.5,.6,.7,.8,.9,1.,1.15,1.35,1.6,2.])
for nm in sys.argv[2:]:
    z=np.load(f"st_{w}_{nm}.npz"); f,g=(torch.from_numpy(z[k]).float() for k in "fg"); y=torch.from_numpy(z["y"]); wi=z["w"]; n=len(y); N_=np.zeros((n,len(TA))); K_=N_.copy(); H_=np.zeros(n); FP=0.; en=np.zeros((n,3))
    for s in chunks(n,128):
        lp=(f[s]@E.T).log_softmax(-1); p=lp.exp(); l=(g[s]@E.T); lq=l.log_softmax(-1); H_[s]=-(lq.exp()*lq).sum(1).numpy(); hp=(p*lp).sum(1); FP+=float(-lp.gather(1,y[s,None]).sum()); en[s,0]=-hp.numpy()
        for j,t in enumerate(TA): r=(t*lq).log_softmax(-1); N_[s,j]=-r.gather(1,y[s,None])[:,0].numpy(); K_[s,j]=(hp-(p*r).sum(1)).numpy()
    FP/=n; j1=9; raw=N_[:,j1].mean()-FP; tb=[]
    def cv(b):
        out=0.
        for h in (0,1):
            for c in np.unique(b):
                a=(wi%2==h)&(b==c); q=(wi%2!=h)&(b==c)
                if a.sum() and q.sum(): out+=N_[q,N_[a].mean(0).argmin()].sum()
        return out/n-FP
    q=np.quantile(H_,np.arange(1,6)/6); B=np.digitize(H_,q); best=[float(TA[N_[B==c].mean(0).argmin()]) for c in range(6)]; ot=TA.numpy()[K_.argmin(1)]
    say(w,nm,f"excess raw {raw:.3f} | one tau {cv(np.zeros(n)):.3f} | tau by own entropy, 6 bins {cv(B):.3f} (best tau low to high entropy {best}) | KL raw {K_[:,j1].mean():.3f}, best single tau {K_.mean(0).min():.3f}, ORACLE tau a token {K_.min(1).mean():.3f} | oracle tau quartiles {np.quantile(ot,[.25,.5,.75])} | tokens wanting softer {np.mean(ot<1):.2f} sharper {np.mean(ot>1):.2f} | loss share of the {np.mean(ot<1):.2f}: {K_[ot<1,j1].sum()/K_[:,j1].sum():.2f} | entropy orig {en[:,0].mean():.3f} compressed {H_.mean():.3f}")
