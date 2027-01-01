"""Where S -> J is lost: softmax curvature, cross terms, or propagation. Final-state perturbations of the 56 singles, subsampled positions."""
from common import *
z=torch.load(H/"dh_smol.pt"); D=z["D"].float(); f=z["f"]; Dj=z["Dj"]; keys=z["keys"]; V=__import__('carto_any').load_model('HuggingFaceTB/SmolLM2-360M','f8027fd0eaeea54caa13c31d31b9fdc459c38b49').embed_tokens.weight; n=len(keys); G=torch.zeros(n,n,dtype=torch.float64); a=np.zeros(6); one=np.zeros(n); Np=f.shape[0]; half=Np//2
sp=[]
for p in range(Np):
    l=f[p]@V.T; pr=l.softmax(-1); Z=D[:,p]@V.T; mu=Z@pr; C=Z-mu[:,None]; g=((C*pr)@C.T).double(); G+=g
    kl=lambda d:float((pr*(l.log_softmax(-1)-(l+d).log_softmax(-1))).sum())
    lp=l.log_softmax(-1); q=(l+Z).log_softmax(-1); k1=(pr*(lp-q)).sum(1).numpy(); one+=k1; dj=Dj[p]@V.T
    row=[k1.sum(),.5*float(g.trace()),.5*float(g.sum()),kl(Z.sum(0)),kl(dj),.5*float((pr*(dj-(pr*dj).sum())**2).sum())]; a+=row; sp.append(row)
a/=Np; G=(G/Np).numpy(); np.savez(H/"gram_smol.npz",G=G,one=one/Np,sp=np.array(sp))
print(f"positions {Np}. S {a[0]:.3f} | S quadratic {a[1]:.3f} | quadratic of the sum {a[2]:.3f} | KL of the summed final-state errors {a[3]:.3f} | true joint KL {a[4]:.3f} | quadratic of true joint {a[5]:.3f}")
d=np.sqrt(np.diag(G)); c=G/d/d[:,None]; off=c[~np.eye(n,dtype=bool)]; print("cosines under the Fisher metric: mean",off.mean().round(3),"sd",off.std().round(3)); 
L=np.array([k[0] for k in keys]); 
for lo,hi in ((0,1),(1,4),(4,12),(12,20),(20,32)):
    print("mean cosine of blocks",lo,hi-1,"with",[(a0,b0-1,c[np.ix_((L>=lo)&(L<hi),(L>=a0)&(L<b0))][~np.eye(n,dtype=bool)[np.ix_((L>=lo)&(L<hi),(L>=a0)&(L<b0))]].mean().round(3)) for a0,b0 in ((0,1),(1,4),(4,12),(12,20),(20,32))])
sp=np.array(sp); o=np.argsort(sp[:,0]); q=np.array_split(o,8); print("by octile of per-token S: S -> joint KL"," ".join(f"{sp[i,0].mean():.2f}->{sp[i,4].mean():.2f}" for i in q))
w=np.sort(sp[:,4])[::-1]; print("share of the joint KL in the top 10% tokens",(w[:Np//10].sum()/w.sum()).round(3))
