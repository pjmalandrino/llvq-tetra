"""What in the 'other token' control works: its context-free mean or its own content? shares, one coefficient for the text, Fisher metric at the original. usage: split2.py q NAME.."""
from an import *
w=sys.argv[1]; m=start(w); E=m.embed_tokens.weight.data; lu=unigram(w,len(E))
for nm in sys.argv[2:]:
    z=np.load(f"st_{w}_{nm}.npz"); f,g=(torch.from_numpy(z[k]).float() for k in "fg"); n=len(f); sf=sum((f[s]@E.T).log_softmax(-1).sum(0) for s in chunks(n))/n; R_=[]
    for sh in (1009,2003):
        num=np.zeros(3); den=num.copy(); T=0.
        for s in chunks(n,96):
            lp=(f[s]@E.T).log_softmax(-1); p=lp.exp(); r=p.sqrt(); cen=lambda x:(x-(p*x).sum(1,keepdim=True))*r; e=cen((g[s]@E.T).log_softmax(-1)-lp); T+=float(e.square().sum()); lo=(f[(torch.arange(n)[s]+sh)%n]@E.T).log_softmax(-1)
            for j,d in enumerate((sf-lp,lo-sf,lo-lp)): d=cen(d); num[j]+=float((e*d).sum()); den[j]+=float(d.square().sum())
        R_.append(num**2/den/T)
    say(w,nm,"one coefficient: towards the mean prediction",R_[0][0].round(3),"| along what another token adds to the mean",np.mean(R_,0)[1].round(4),"| towards another token",np.mean(R_,0)[2].round(3))
