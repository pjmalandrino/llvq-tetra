"""contr.py w c : e = -alpha g + r per group; joints with the two parts signed separately."""
from lib7 import *
w,c=sys.argv[1:3]; N=Net(w,c,stride=4); G=[k for k in N.G if k!=(0,"attn")]; al={};E={}
h=N.st[0]
for k in N.G:
    if k[1]=="attn": h=N.st[k[0]]
    o=N.out(k,h,False); q=N.out(k,h,True); s=(h+o).square().sum(-1,keepdim=True).rsqrt() ; o_=(o*s)[:,1:]; e=((q-o)*s)[:,1:]
    al[k]=-float((e*o_).sum()/(o_*o_).sum()); E[k]=float((e*e).sum()/(o_*o_).sum()); h=h+o
def joint(par,per):
    h=N.st[0]
    for L in range(N.n):
        for g in("attn","mlp"):
            k=(L,g); o=N.out(k,h,False)
            if k in par: e=N.out(k,h,True)-o; p=-al[k]*o; o=o+par[k]*p+per[k]*(e-p)
            h=h+o
        h[:,0]=N.first[L]
    return N.kl(N.fin(h))[0]
one={k:1. for k in G}; neg={k:-1. for k in G}; zero={k:0. for k in G}; r=np.random.default_rng(11)
A=np.array([al[k] for k in N.G]); Es=np.array([E[k] for k in N.G]); rk=lambda x:np.argsort(np.argsort(x)); say(w,c,"alpha",np.round(A,3).tolist()); say("spearman(alpha,E)",np.corrcoef(rk(A),rk(Es))[0,1],"median alpha/E",np.median(A/Es),"sum alpha attn/mlp",A[2::2].sum(),A[1::2].sum())
say("true",joint(one,one),"mirror",joint(neg,neg),"shrink only",joint(one,zero),"r only",joint(zero,one),"grow only",joint(neg,zero),"r mirrored only",joint(zero,neg))
say("r true, shrink flipped",joint(neg,one)); say("shrink kept, r mirrored",joint(one,neg))
D=[{k:float(x) for k,x in zip(G,r.choice([-1,1],len(G)))} for _ in range(6)]
x=[joint(one,d) for d in D]; say("shrink kept, r random",np.mean(x),"sd",np.std(x,ddof=1),np.round(x,3).tolist())
x=[joint(d,one) for d in D]; say("shrink random, r true",np.mean(x),"sd",np.std(x,ddof=1),np.round(x,3).tolist())
x=[joint(zero,d) for d in D]; say("no shrink, r random",np.mean(x),"sd",np.std(x,ddof=1),np.round(x,3).tolist())
x=[joint(d,d) for d in D]; say("whole error random",np.mean(x),"sd",np.std(x,ddof=1),np.round(x,3).tolist())
