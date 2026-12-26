"""ln.py w c...: exact split KL = L + N of joints, one lambda for all positions (Fisher projection of the logit error on a = unigram - original). A0 original."""
from lib7 import *
w=sys.argv[1]; ids=torch.from_numpy(sb.split_ids(*M[w],"train",R/"cache")[:2_000_000].astype(np.int64))
for c in sys.argv[2:]:
    N=Net(w,c,stride=8); G=[k for k in N.G if k!=(0,"attn")]; lp=(N.f@N.E.T).log_softmax(-1); p=lp.exp(); u=torch.bincount(ids,minlength=lp.shape[1]).float()+.1; lu=(u/u.sum()).log().to(DEV)
    cen=lambda d:d-(p*d).sum(-1,keepdim=True); ip=lambda a,b:float((p*a*b).sum(-1).mean()); a=cen(lu-lp); aa=ip(a,a)
    for nm,cc in (("joint",{k:1 for k in G}),("mlp",{k:1 for k in G if k[1]=="mlp"}),("attn",{k:1 for k in G if k[1]=="attn"})):
        lq=(N.run(cc)@N.E.T).log_softmax(-1); lam=ip(cen(lq-lp),a)/aa; r=((1-lam)*lp+lam*lu).log_softmax(-1); K=float((p*(lp-lq)).sum(-1).mean()); L=float((p*(lp-r)).sum(-1).mean()); say(f"{w} {c:12s} {nm:5s} KL {K:.4f} lambda {lam:.4f} L {L:.4f} N {K-L:.4f}")
    del N
