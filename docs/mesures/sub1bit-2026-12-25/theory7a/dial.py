"""dial.py w c : S(t), Z(t), kappa(t) in the output frame. A0 original in Z, out of S. All distances of lib7.kl."""
from lib7 import *
w,c=sys.argv[1:3]; N=Net(w,c,stride=8); G=[k for k in N.G if k!=(0,"attn")]; out=[]; nm=["KL","CE","KLrev","mean-lnBC","-lnmeanBC","1-BC","angle"]
ids=torch.from_numpy(sb.split_ids(*M[w],"train",R/"cache")[:2_000_000].astype(np.int64)); lp=(N.f@N.E.T).log_softmax(-1); p=lp.exp(); u=torch.bincount(ids,minlength=lp.shape[1]).float()+.1; lu=(u/u.sum()).log().to(DEV)
cen=lambda d:d-(p*d).sum(-1,keepdim=True); ip=lambda a,b:float((p*a*b).sum(-1).mean()); a=cen(lu-lp); aa=ip(a,a)
def lnl(cc):
    lq=(N.run(cc)@N.E.T).log_softmax(-1); lam=ip(cen(lq-lp),a)/aa; r=((1-lam)*lp+lam*lu).log_softmax(-1); K=float((p*(lp-lq)).sum(-1).mean()); L=float((p*(lp-r)).sum(-1).mean()); return lam,L,K-L
for t in (.125,.25,.5,.75,1.):
    P=np.array([N.KL({k:t}) for k in G]); z=np.array(N.KL({k:t for k in G})); a0=N.KL({(0,"attn"):t}); za=N.KL({k:t for k in N.G}); s=P.sum(0); out.append(np.r_[t,s,z,a0,za]); np.save(H/f"dial_{w}_{c}.npy",np.array(out))
    la=lnl({k:t for k in G}); say(f"{w} {c} t {t}: lambda {la[0]:.4f} lambda/S {la[0]/s[0]:.4f} L {la[1]:.4f} N {la[2]:.4f} L/S2 {la[1]/s[0]**2:.3f} N/S {la[2]/s[0]:.3f}"); say(f"{w} {c} t {t}: S {s[0]:.5f} S/t2 {s[0]/t/t:.4f} (mlp {P[0::2,0].sum()/t/t:.4f} attn {P[1::2,0].sum()/t/t:.4f}) Z {z[0]:.5f} Z/t2 {z[0]/t/t:.4f} kappa {z[0]/s[0]:.4f} | A0 {a0[0]:.5f} Z with A0 {za[0]:.4f} | other units "+" ".join(f"{n} {y/x:.3f}" for n,x,y in zip(nm[1:],s[1:],z[1:])))
