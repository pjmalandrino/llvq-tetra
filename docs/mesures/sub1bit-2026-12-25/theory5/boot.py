"""Bootstrap over the 20 windows of lambda, L, N (saved states). usage: boot.py w NAME..  (paired: the first two names are also differenced)"""
from an import *
w=sys.argv[1]; m=start(w); E=m.embed_tokens.weight.data; lu=unigram(w,len(E)); G_=np.array([.05,.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.7]); D={}
for nm in sys.argv[2:]:
    z=np.load(f"st_{w}_{nm}.npz"); f,g=(torch.from_numpy(z[k]).float() for k in "fg"); wi=z["w"]; n=len(f); KL=np.zeros(n); A=np.zeros((n,len(G_),2))
    for s in chunks(n,128):
        lp=(f[s]@E.T).log_softmax(-1); lq=(g[s]@E.T).log_softmax(-1); p=lp.exp(); KL[s]=(p*(lp-lq)).sum(1).numpy()
        for j,l in enumerate(G_): t=lp-l*(lp-lu); t=t-t.logsumexp(1,keepdim=True); r=t-lq; A[s,j,0]=(p*r).sum(1).numpy(); A[s,j,1]=(t.exp()*r).sum(1).numpy()
    D[nm]=(np.array([KL[wi==k].mean() for k in range(20)]),np.array([A[wi==k].mean(0) for k in range(20)]))
def rd(d,i):
    K=d[0][i].mean(); a=d[1][i].mean(0); x=a[:,0]-a[:,1]; j=np.where(np.sign(x[:-1])!=np.sign(x[1:]))[0]
    if not len(j): return np.full(4,np.nan)
    j=j[0]; t=x[j]/(x[j]-x[j+1]); N=a[j,1]+t*(a[j+1,1]-a[j,1]); return np.array([K,G_[j]+t*(G_[j+1]-G_[j]),K-N,N])
rng=np.random.default_rng(0); I=[rng.integers(0,20,20) for _ in range(400)]; al=np.arange(20); np.set_printoptions(precision=3,suppress=True)
for nm,d in D.items(): say(w,nm,"KL lambda L N",rd(d,al),"se",np.nanstd([rd(d,i) for i in I],0))
k=list(D)
for a,b in zip(k[::2],k[1::2]): say(w,a,"->",b,"fall of KL, L, N",(rd(D[a],al)-rd(D[b],al))[[0,2,3]],"se",np.nanstd([(rd(D[a],i)-rd(D[b],i))[[0,2,3]] for i in I],0))
