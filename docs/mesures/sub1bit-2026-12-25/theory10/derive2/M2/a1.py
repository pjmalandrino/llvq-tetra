"""Question 1 on the saved arrays only. No model."""
import numpy as np, sys
from scipy.stats import spearmanr, pearsonr
P="/Users/pjmalandrino/llvq-sub1bit-runs/autoquant/sub1/prices/"
R=np.load(P+"R.npz"); KH,CK,R=R["KH"],R["check"],R["R"]; L=np.load(P+"L.npz"); KP,L=L["KP"],L["L"]
z=np.load(P+"s1.npz"); S=np.array([z["kl"][g,z["hand"][g]] for g in range(84)]); c0=z["c0"]
import csv
rows=[r for r in csv.DictReader(open(P+"s1.csv")) if r["hand"]=="1"]; order=[(int(r["block"]),r["group"]) for r in rows]
assert len(order)==84 and all(abs(float(r["kl"])-S[i].mean())<1e-6 for i,r in enumerate(rows))
SS=np.zeros((28,3,16)); K=["qk","vo","mlp"]
for i,(b,g) in enumerate(order): SS[b,K.index(g)]=S[i]
S=SS; r,l,s=R.mean(2),L.mean(2),S.mean(2); sp=lambda a,b: spearmanr(np.ravel(a),np.ravel(b))[0]
if __name__=="__main__":
    print("KL: HAND %.4f  LR %.4f  c0 %.5f ; per window ratio KP/KH"%(KH.mean(),KP.mean(),c0.mean()),np.round(np.sort(KP/KH),2),"r",round(pearsonr(KP,KH)[0],3))
    print("sums R %.4f L %.4f S1 %.4f ; sumR/KH %.3f sumL/KP %.3f"%(r.sum(),l.sum(),s.sum(),r.sum()/KH.mean(),l.sum()/KP.mean()))
    print("by kind R",r.sum(0),"L",l.sum(0),"S",s.sum(0),"L/R",l.sum(0)/r.sum(0))
    for a in range(0,28,4): print("blocks",a,a+3,"R",np.round(r[a:a+4].sum(0),3),"L",np.round(l[a:a+4].sum(0),3),"L/R",np.round(l[a:a+4].sum(0)/r[a:a+4].sum(0),2),"all",round(l[a:a+4].sum()/r[a:a+4].sum(),2))
    d=l-r; o=np.argsort(-np.abs(d).ravel()); tot=d.sum(); print("excess sum",tot,"; share of signed excess in top 5, 10, 20 |d|:",[round(d.ravel()[o[:n]].sum()/tot,2) for n in (5,10,20)])
    for i in o[:14]: b,k=divmod(i,3); print("   block %d %s R %.4f L %.4f S1 %.4f"%(b,K[k],r[b,k],l[b,k],s[b,k]))
    print("rank L,R all",sp(l,r),"kinds",[round(sp(l[:,k],r[:,k]),3) for k in range(3)],"pearson log in kind",[round(pearsonr(l[:,k],r[:,k])[0],3) for k in range(3)])
    for name,sl in (("without block 0",slice(1,28)),("without blocks 0-2",slice(3,28)),("blocks 3-26",slice(3,27))): print(name,"rank kinds",[round(sp(l[sl,k],r[sl,k]),3) for k in range(3)],"L/R",(l[sl].sum(0)/r[sl].sum(0)).round(2))
    # reliability
    g=np.random.default_rng(0); rr=[];
    for _ in range(500):
        p=g.permutation(16); a,b=p[:8],p[8:]
        f=lambda X,i,k: X[:,k][:,i].mean(1)
        rr.append([[sp(f(R,a,k),f(R,b,k)),sp(f(L,a,k),f(L,b,k)),(sp(f(L,a,k),f(R,b,k))+sp(f(L,b,k),f(R,a,k)))/2,sp(f(S,a,k),f(S,b,k))] for k in range(3)])
    rr=np.median(rr,0); SB=lambda x:2*x/(1+x)
    for k in range(3): a,b,c,e=rr[k]; print(K[k],"split half R %.3f L %.3f S %.3f -> 16-window R %.3f L %.3f ; cross-half L,R %.3f ; same windows %.3f ; corrected %.3f"%(a,b,e,SB(a),SB(b),c,sp(l[:,k],r[:,k]),c/np.sqrt(a*b)))
    # where the L/R ratio moves
    dep=np.arange(28)
    for k in range(3):
        q=np.log(np.maximum(l[:,k],1e-5)/np.maximum(r[:,k],1e-5)); ok=(l[:,k]>0)&(r[:,k]>0)
        print(K[k],"spearman of log L/R with depth %.2f, with S1 %.2f, with S1/R %.2f (n=%d)"%(sp(q[ok],dep[ok]),sp(q[ok],s[ok,k]),sp(q[ok],(s/r)[ok,k]),ok.sum()))
    # variance decomposition of log ratio
    ok=(l>0)&(r>0); q=np.where(ok,np.log(np.where(ok,l,1)/np.where(ok,r,1)),np.nan)
    km=np.nanmean(q,0); print("log L/R mean by kind",km.round(2),"sd in kind",np.nanstd(q,0).round(2))
    # sum d per window against KP-KH
    print("window: corr of sum(L-R) with KP-KH",round(pearsonr((L-R).sum((0,1)),KP-KH)[0],2)); print("table block, R x3, L x3, S x3"); 
    for b in range(28): print(b,np.round(r[b],4),np.round(l[b],4),np.round(s[b],4))
