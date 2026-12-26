"""gram.py w c : superposition on the intact model. For every single splice keep the logit shift d_i (positions 1::8), form D = sum d_i.
Prints: quadratic (Fisher) sum of singles, |D|^2, coherence; KL of p against softmax(z + D) (superposition), sign-averaged superposition, scaled; share of D and of the true joint along the unigram direction; cosine D/true joint."""
from lib7 import *
w,c=sys.argv[1:3]; N=Net(w,c,nw=8,stride=8); G=[k for k in N.G if k!=(0,"attn")]
lz=lambda g:g@N.E.T
z=lz(N.f); lp=z.log_softmax(-1); p=lp.exp(); cen=lambda d:d-(p*d).sum(-1,keepdim=True); ip=lambda a,b:float((p*a*b).sum(-1).mean())
ids=torch.from_numpy(sb.split_ids(*M[w],"train",R/"cache")[:2_000_000].astype(np.int64)); u=(torch.bincount(ids,minlength=z.shape[1]).float()+.1); lu=(u/u.sum()).log().to(DEV); a=cen(lu-lp); a2=ip(a,a)
KLd=lambda d:float((p*(lp-(z+d).log_softmax(-1))).sum(-1).mean())
rng=np.random.default_rng(3); E=torch.from_numpy(rng.choice([-1.,1.],(8,len(G))).astype(np.float32)).to(DEV); D=torch.zeros_like(z); Ds=[torch.zeros(1,1,device=DEV) for _ in range(8)]; q=[];ks=[];lam=[]; Dg={"attn":0.,"mlp":0.}
for i,k in enumerate(G):
    g=N.run({k:1}); d=cen(lz(g)-z); D+=d; Dg[k[1]]=Dg[k[1]]+d; q.append(ip(d,d)/2); ks.append(KLd(d)); lam.append(ip(d,a)/a2)
    for j in range(8): Ds[j]=Ds[j]+E[j,i]*d
J=cen(lz(N.run({k:1 for k in G}))-z); S=sum(ks)
say(w,c,"S'",S,"quad sum",sum(q),"| quad(D)/sum",ip(D,D)/2/sum(q),"attn",ip(Dg["attn"],Dg["attn"])/2/sum(q[1::2]) ,"mlp",ip(Dg["mlp"],Dg["mlp"])/2/sum(q[0::2]),"cross attn-mlp",ip(Dg["attn"],Dg["mlp"])/sum(q))
say("KL superposed",KLd(D),"sign-averaged",np.mean([KLd(x) for x in Ds]),"true joint",KLd(J),"quad joint",ip(J,J)/2)
say("cos(D,J)",ip(D,J)/(ip(D,D)*ip(J,J))**.5,"|J|/|D|",(ip(J,J)/ip(D,D))**.5,"proj J on D",ip(D,J)/ip(D,D))
say("lambda: sum of singles",sum(lam),"joint",ip(J,a)/a2,"1-prod",1-np.prod(1-np.array(lam)),"a2/2",a2/2)
Dp=D-a*(sum(lam)); say("coherence off the unigram: quad(D perp)/sum quad perp",ip(Dp,Dp)/2/(sum(q)-a2/2*sum(np.square(lam))),"along:",a2/2*sum(lam)**2/(a2/2*sum(np.square(lam))),"share of quad(D) along",a2*sum(lam)**2/ip(D,D),"share of J",(ip(J,a)**2/a2)/ip(J,J))
for t in(.25,.5): x=N.run({k:t for k in G}); say("joint at amplitude",t,"KL/t^2",KLd(cen(lz(x)-z))/t/t,"superposed",KLd(t*D)/t/t)
np.savez(H/f"gram_{w}_{c}.npz",q=q,ks=ks,lam=lam)
