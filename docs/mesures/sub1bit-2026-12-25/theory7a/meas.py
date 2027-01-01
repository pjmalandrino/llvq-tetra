"""meas.py Q06|PLE neurons|product : singles (+,-), joints, sign draws (antithetic), random subsets. Writes meas_<w>_<c>.npz + log"""
from lib7 import *
w,c=sys.argv[1:3]; N=Net(w,c,stride=4); A0=(0,"attn"); G=[k for k in N.G if k!=A0]; rng=np.random.default_rng(7)
say("null",N.KL({})); o={}
o["all"]=N.KL({k:1 for k in N.G}); o["joint"]=N.KL({k:1 for k in G}); o["joint-"]=N.KL({k:-1 for k in G}); o["mlp"]=N.KL({k:1 for k in G if k[1]=="mlp"}); o["attn"]=N.KL({k:1 for k in G if k[1]=="attn"})
say({k:np.round(v,4).tolist() for k,v in o.items()})
P=np.array([N.KL({k:1}) for k in N.G]); Q=np.array([N.KL({k:-1}) for k in N.G]); say("S all",P[:,0].sum(),"A0",P[0,0],"S'",P[1:,0].sum(),"S'(-)",Q[1:,0].sum(),"CE S'",P[1:,1].sum())
say("mlp S",P[1::2,0].sum(),"(-)",Q[1::2,0].sum(),"attn S'",P[2::2,0].sum(),"(-)",Q[2::2,0].sum())
eps=[];Fe=[]
for i in range(12):
    e=rng.choice([-1,1],len(G)); eps+=[e,-e]; Fe+=[N.KL(dict(zip(G,e))),N.KL(dict(zip(G,-e)))]
eps=np.array(eps);Fe=np.array(Fe); pm=Fe[:,0].reshape(-1,2).mean(1); say("signs mean",Fe[:,0].mean(),"se",pm.std(ddof=1)/12**.5,"sd draws",Fe[:,0].std(ddof=1),"min max",Fe[:,0].min(),Fe[:,0].max())
nm=["KL","CE","KLrev","mean -lnBC","-ln mean BC","1-BC","angle"]
say("unit: sum of singles (avg of +,-) | sign joint / sum | true joint / sum(+)")
for j in range(7): sp=P[1:,j].sum(); ss=(P[1:,j].sum()+Q[1:,j].sum())/2; say(f"  {nm[j]:12s} {ss:.4f} | {Fe[:,j].mean()/ss:.3f} | {o['joint'][j]/sp:.3f}")
sub=[];Fs=[];pp=[]
for p in (.125,.25,.5,.75):
    for i in range(6):
        m=np.zeros(len(G),bool); m[rng.permutation(len(G))[:round(p*len(G))]]=1; sub.append(m); Fs.append(N.KL({k:1 for k,z in zip(G,m) if z})); pp.append(p)
    f=np.array(Fs[-6:])[:,0]; s=np.array([P[1:,0][m].sum() for m in sub[-6:]]); say("subset",p,"KL",f.mean(),"partial S",s.mean(),"ratio of means",f.mean()/s.mean(),"sd ratio",(f/s).std(ddof=1))
np.savez(H/f"meas_{w}_{c}.npz",P=P,Q=Q,eps=eps,Fe=Fe,sub=np.array(sub),Fs=np.array(Fs),pp=np.array(pp),**{k.replace("-","m"):np.array(v) for k,v in o.items()}); say("done")
