"""The reproduction gate of arXiv 2608.08188, figure 4, 0.6B (theory9/rival/GATE.md). Net(restore=False) written block by block: all tokens, position 0 in every sum, nothing restored, all 28 blocks coded.
128 contiguous blocks of 1,024 of WikiText-2 VALIDATION. Also kept: the same sums without position 0 (fallback 1), and block 27 after the final norm (fallback 2).
usage: gate.py i|q weightsdir|rtn3 tag"""
import os,sys; os.environ["DEV"]="mps"; sys.path[:0]=["/Users/pjmalandrino/llvq-sub1bit-runs/theory5"]; from lib import *; from gq2 import MOD,rtng; from ids import ids_; import csv; from scipy.stats import spearmanr
w,src,tag=sys.argv[1:4]; T=1024; NB=128; ids=ids_(w,"validation"); X=torch.from_numpy(ids[:NB*T].reshape(NB,T).copy()).long(); o=cy.load_model(*MOD[w]).to(DEV).eval(); m=cy.load_model(*MOD[w]).to(DEV).eval(); P_=pe_(o,T); L=len(o.layers); BS=8
for l in range(L):
    x=load_file(str(Path(src)/f"{l:02d}.safetensors")) if src[:3]!="rtn" else {t:rtng(o.layers[l].get_submodule(p).weight.data,int(src[3])) for t,p in ch.PATHS.items() if t in "q k v o gate up down".split()}; assert len(x)==7
    for t,v in x.items(): m.layers[l].get_submodule(ch.PATHS[t]).weight.data=v.float().to(DEV)
f=lambda B,h:B(h,attention_mask=None,position_embeddings=P_); emb=lambda:torch.cat([o.embed_tokens(X[i:i+BS].to(DEV)).cpu() for i in range(0,NB,BS)]); H=emb(); Q=H.clone(); D=H.shape[-1]; rows=[]
V=("h","F","d","P","C","I","T","PC","PI","CI")
for l in range(L):
    A={(k,z):0. for k in V for z in (0,1)}; Ch={(k,z):0 for k in ("F","T","C") for z in (0,1)}; N_={k:0. for k in ("F","P","C","I","T")}
    for i in range(0,NB,BS):
        h,q=H[i:i+BS].to(DEV),Q[i:i+BS].to(DEV); F_=f(o.layers[l],h); Fq=f(o.layers[l],q); C_=f(m.layers[l],h); T_=f(m.layers[l],q); v=dict(h=h,F=F_,d=q-h,P=Fq-F_,C=C_-F_,I=T_-Fq-C_+F_,T=T_-F_)
        for z in (0,1):
            u={k:x[:,z:] for k,x in v.items()}
            for k in ("h","F","d","P","C","I","T"): A[k,z]+=float(u[k].square().sum(-1).cpu().double().sum())
            for k in ("PC","PI","CI"): A[k,z]+=2*float((u[k[0]]*u[k[1]]).sum(-1).cpu().double().sum())
            for k in ("F","T","C"): Ch[k,z]=Ch[k,z]+u[k].reshape(-1,D).square().sum(0).cpu().double().numpy()
        if l==L-1:
            nm=o.norm; a,b,c,d=nm(F_),nm(Fq),nm(C_),nm(T_); 
            for k,x in dict(F=a,P=b-a,C=c-a,I=d-b-c+a,T=d-a).items(): N_[k]+=float(x.square().sum(-1).cpu().double().sum())
        H[i:i+BS]=F_.cpu(); Q[i:i+BS]=T_.cpu()
    r=dict(l=l)
    for z in (0,1):
        F0=A["F",z]; s="" if z==0 else "_no0"; r.update({"R"+s:A["d",z]/A["h",z],"Rprop"+s:A["P",z]/F0,"Q"+s:A["C",z]/F0,"RI"+s:A["I",z]/F0,"Rout"+s:A["T",z]/F0,"PC"+s:A["PC",z]/F0,"PI"+s:A["PI",z]/F0,"CI"+s:A["CI",z]/F0,"Rch50"+s:float(np.median(Ch["T",z]/Ch["F",z])),"Qch50"+s:float(np.median(Ch["C",z]/Ch["F",z]))})
    if l==L-1: r.update({"normF_"+k:v/N_["F"] for k,v in N_.items()})
    rows.append(r)
def ppl(S):
    t=n=0.
    for i in range(0,32): lp=(o.norm(S[i:i+1].to(DEV))[0,:-1]@o.embed_tokens.weight.T).log_softmax(-1); t-=float(lp.gather(1,X[i,1:,None].to(DEV)).cpu().double().sum()); n+=T-1
    return float(np.exp(t/n))
fp,cp=ppl(H),ppl(Q); g=lambda k:np.array([r[k] for r in rows]); np.savez(SY_/f"d/gate_{tag}.npz",fp=fp,coded=cp,**{k:g(k) for k in rows[1]},**{k:v for k,v in rows[-1].items() if k[:4]=="norm"}) if (SY_:=Path(__file__).parent) else 0
fig=[r for r in csv.DictReader(open(R/"theory9/rival/fig4_digitised.csv")) if r["model"]=="0.6B"]; c=lambda k:np.array([float(r[k]) for r in fig]); say(tag,"perplexity, 32 windows of 1,024: original",round(fp,3),"coded",round(cp,3))
def score(s,nm):
    Rr,Q_,Pp,I_=g("R"+s),g("Q"+s),g("Rprop"+s),g("RI"+s); G=np.r_[np.nan,Pp[1:]/Rr[1:]]; Rh=[0.]
    for l in range(L): Rh.append((G[l]*Rh[-1] if l else 0)+Q_[l])
    Rh=np.array(Rh); x,y=np.log(Rh[1:L]),np.log(Rr[1:L]); r2=1-((y-x)**2).sum()/((y-y.mean())**2).sum(); rt=Rh[1:L]/Rr[1:L]; tot=Pp+Q_+I_; sh=np.stack([Pp/tot,Q_/tot,I_/tot])[:,1:]; th=np.stack([sh[:,j].mean(1) for j in np.array_split(np.arange(L-1),3)]); th=th/th.sum(1,keepdims=True)
    G_=c("G_l_global"); gap=np.abs(G[3:27]-G_[2:26]); sp=float(spearmanr(G[1:L],G_).statistic); ic=th[:,2]/th[:,1]; tI=np.array([.25,.80,.66]); tP=np.array([.91,.91,.82]); m6=float(np.median(g("Rch50"+s)[1:L]/c("Rout_ch50_after_block"))); m7=float(np.median(g("Qch50"+s)[1:L]/c("Q_ch50")))
    out={"T1":(np.median(gap)<=.06 and sp>=.8 and G[2]<.25,f"median gap on G {np.median(gap):.3f} (max .06), Spearman {sp:.2f} (min .8), G_2 {G[2]:.3f} (under .25); G_1 {G[1]:.2f}, G_27 {G[27]:.2f}"),
     "T2":(r2>=.95,f"log-R2 {r2:.3f} (min .95)"),"T3":(rt.min()>=.65 and rt.max()<=1.2,f"Rhat/R {rt.min():.2f} to {rt.max():.2f} (.65 to 1.20), last {rt[-1]:.2f}"),
     "T4":(bool(((ic/tI<=1.5)&(ic/tI>=1/1.5)).all()),f"I/C by thirds {ic.round(2).tolist()} for .25 .80 .66 (factor 1.5)"),"T5":(bool((np.abs(th[:,0]-tP)<=.05).all()),f"share of P {th[:,0].round(3).tolist()} for .91 .91 .82 (.05)"),
     "T6":(.8<=m6<=1.25,f"median ratio of the channel median of R {m6:.2f} (.8 to 1.25)"),"T7":(.75<=m7<=1.33,f"median ratio of the channel median of Q {m7:.2f} (.75 to 1.33)")}
    for k,(ok,t) in out.items(): say("SCORE",tag,nm,k,"PASS" if ok else "FAIL",t)
    say("G",nm,G[1:].round(3).tolist()); say("I/C by block",nm,(I_/Q_).round(2).tolist())
score("","all tokens"); score("_no0","without position 0")
z=rows[-1]; say("block 27, G before the final norm",round(z["Rprop"]/z["R"],3),"after it",round(z["normF_P"]/z["R"],3),"(theirs 1.78)")
