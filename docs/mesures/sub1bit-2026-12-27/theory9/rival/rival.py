"""The source-propagation recursion of arXiv 2608.08188 (Zhou et al., eq. 10 to 19 and S9 to S19), and bridges from its scalar to the output KL.
Importing this file loads no model. The bench of synth2 is opened only by bench(); NEVER RUN on a language model when this file was written (only toy.py was).

 THEIRS, per transformer block l, H_l = clean state entering it, d_l = Hq_l - H_l, F / Fq = original / coded block (residual path included):
   P = F(H+d) - F(H)     C = Fq(H) - F(H)     I = Fq(H+d) - F(H+d) - Fq(H) + F(H)     T = P + C + I                                    (11)
   R_l = |d_l|^2/|H_l|^2 , R_prop, Q, R_I = |P|^2, |C|^2, |I|^2 over |F(H)|^2 , sums over tokens and channels                          (12, 13)
   G_l = R_prop / R_l                                                                                                                 (14)
   R_(l+1) = G_l R_l + Q_l + D_l exactly (16, 17);   Rhat_(l+1) = G_l Rhat_l + Q_l , Rhat_0 = 0 (18), unrolled in (19)
 G_l is read on Hq, the true damaged state: truth() needs the coded model END TO END. This is their method.
 OURS, marked as such: gains() replaces that reading by one that uses the coded blocks one at a time, and bridges() turns the scalar into a KL. The paper has neither.

usage (later, GPU):  rival.py q T rtn3 predict      single blocks only, writes d/rv_pred_<net>_<kind>.npz
                     rival.py q T rtn3 truth        assembled pass; refuses if the prediction is absent"""
import sys
from pathlib import Path
import numpy as np, torch
HERE=Path(__file__).resolve().parent; OUT=HERE/"d"

class Net:
    """L blocks. org(l,h), cod(l,h): state after block l. H: clean states H_0..H_L. kl(h): KL(original || last state h). restore: position 0 put back to its clean value after every block and left out of every sum (local bench); False = paper."""
    def __init__(s,L,org,cod,H,kl,restore=True): s.L,s.org,s.cod,s.H,s.kl,s.restore=L,org,cod,H,kl,restore
    def z(s,x):
        if s.restore: x=x.clone(); x[:,0]=0
        return x
    def ip(s,x,y): x,y=(x[:,1:],y[:,1:]) if s.restore else (x,y); return float((x*y).sum(-1).cpu().double().sum())
    def e(s,x): return s.ip(x,x)
    def ch(s,x): x=x[:,1:] if s.restore else x; return x.reshape(-1,x.shape[-1]).float().square().sum(0).cpu().double().numpy()     # energy by channel

def parts(n,l,d):
    """P and C of block l at inherited error d; I is not read here"""
    h=n.H[l]; F=n.H[l+1]; return n.z(n.org(l,h+d)-F), n.z(n.cod(l,h)-F)
def recur(G,Q,R0=0.):
    R=[R0]
    for g,q in zip(G,Q): R.append((g*R[-1] if R[-1]>0 else 0.)+q)          # block 0: Rhat_1 = Q_0
    return np.array(R)

def truth(n):
    """Their measurement. Runs the coded model end to end. Returns one row per block, and the true d_0..d_L"""
    d=torch.zeros_like(n.H[0]); rows=[]; S=[d]
    for l in range(n.L):
        h,F=n.H[l],n.H[l+1]; P,C=parts(n,l,d); T=n.z(n.cod(l,h+d)-F); I=T-P-C; f=n.e(F); r=n.e(d)/n.e(h); p,q,i=n.e(P)/f,n.e(C)/f,n.e(I)/f; pc,pi,ci=(2*n.ip(x,y)/f for x,y in ((P,C),(P,I),(C,I)))
        cF=n.ch(F); med=lambda x:float(np.median(n.ch(x)/cF)); CI=C+I; e2=n.e(C)
        rows.append(dict(l=l,R_in=r,R_out=n.e(T)/f,Rprop=p,Q=q,RI=i,G=p/r if r>0 else np.nan,D=i+pc+pi+ci,PC=pc,PI=pi,CI=ci,R_ch50=med(T),Q_ch50=med(C),c_block=n.ip(C,CI)/e2 if e2 else np.nan,e_block=n.e(CI)/e2 if e2 else np.nan)); d=T; S.append(d)
    return rows,S
def col(rows,k): return np.array([r[k] for r in rows],float)
def describe(rows): return recur(np.nan_to_num(col(rows,"G")),col(rows,"Q"))          # their Fig. 4c: uses the assembled pass

def gains(n,mode="self",seed=0):
    """OURS. The same recursion fed without the assembled pass.
    self: the displacement is their own (11) with I = 0, dhat' = P(dhat) + C, brought to the energy Rhat_l before each gain is read.
    iso : Gaussian displacement, at each position the energy Rhat_l |H|^2 of that position."""
    g=torch.Generator().manual_seed(seed); d=torch.zeros_like(n.H[0]); G,Q,R,S=[],[],[0.],[d]
    for l in range(n.L):
        h,F=n.H[l],n.H[l+1]; f=n.e(F)
        if R[-1]>0:
            if mode=="iso": x=torch.randn(h.shape,generator=g).to(h); d=n.z(x*h.norm(dim=-1,keepdim=True)/x.norm(dim=-1,keepdim=True))
            r=n.e(d)/n.e(h); d=d*(R[-1]/r)**.5
        P,C=parts(n,l,d); G.append(n.e(P)/f/R[-1] if R[-1]>0 else 0.); Q.append(n.e(C)/f); R.append(G[-1]*R[-1]+Q[-1]); d=P+C; S.append(d)
    return np.array(G),np.array(Q),np.array(R),S
def drop_I(n):
    """(11) with I = 0, vector form, one block at a time: K0 of the local law, at block grain and with no energy rescaling"""
    d=torch.zeros_like(n.H[0]); S=[d]
    for l in range(n.L): P,C=parts(n,l,d); d=P+C; S.append(d)
    return S
def energy(n,S): return np.array([n.e(x)/n.e(h) for x,h in zip(S,n.H)])                  # R_l of any law's stream, for the energy target
def bench_stream(S): return S[::2]                                                        # local laws give one state per GROUP: keep block boundaries

def alone(n):
    """output error of every block coded alone, carried by the original network, and its KL (block grain, not the bench's group singles)"""
    U,K=[],[]
    for l in range(n.L):
        d=n.z(n.cod(l,n.H[l])-n.H[l+1])
        for j in range(l+1,n.L): d=n.z(n.org(j,n.H[j]+d)-n.H[j+1])
        U.append(d); K.append(n.kl(n.H[-1]+d) if n.e(d)>0 else 0.)
    return U,np.array(K)
def terms(G,Q):
    """the L terms of (19): Q_l times the product of the later gains"""
    w=np.array(Q,float).copy()
    for l in range(len(Q)): w[l]*=np.prod(G[l+1:])
    return w
def bridges(n,G,Q,U,K,Sdir,draws=16,seed=0):
    """OURS. KL from the scalar recursion. eq19 is the primary one.
    eq19: sum_l +- u_l, u_l the output error of block l alone at the energy of its term in (19); random signs, because (18) drops every overlap. Mean over draws, and its standard error.
    lin : sum_l K_l (term_l / energy of u_l), the small-damage limit of eq19.
    dir : the direction of Sdir[-1] at the energy Rhat_L.     iso: Gaussian output error, energy Rhat_L |h|^2 at every position."""
    f=n.e(n.H[-1]); w=terms(G,Q); a=np.array([n.e(u)/f for u in U]); s=np.divide(w,a,out=np.zeros_like(w),where=a>0); g=torch.Generator().manual_seed(seed); k=[]
    for _ in range(draws):
        x=torch.zeros_like(U[0]); sg=torch.randint(0,2,(n.L,),generator=g)*2-1
        for l in range(n.L): x=x+float(sg[l]*s[l]**.5)*U[l]
        k.append(n.kl(n.H[-1]+x))
    R=w.sum(); v=Sdir[-1]; r=n.e(v)/f; h=n.H[-1]; y=torch.randn(h.shape,generator=g).to(h); y=n.z(y*h.norm(dim=-1,keepdim=True)/y.norm(dim=-1,keepdim=True)); y=y*(R*f/n.e(y))**.5
    return dict(eq19=float(np.mean(k)),eq19_se=float(np.std(k,ddof=1)/draws**.5),lin=float((K*s).sum()),dir=n.kl(h+v*(R/r)**.5) if r>0 else 0.,iso=n.kl(h+y),R_L=float(R))
def floor_dir(n,S,R): return n.kl(n.H[-1]+S[-1]*(R/(n.e(S[-1])/n.e(n.H[-1])))**.5)       # true direction at a predicted energy: error of the energy alone

def bench(net,kind):
    """The synth2 bench as a Net. LOADS THE LANGUAGE MODEL. Block 0's attention stays original there, position 0 is restored, KL on positions 1::4."""
    sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/synth2"); import bench2 as B
    B.setnet(net); B.setkind(kind); b=B.b
    def org(l,h):
        for k in (2*l,2*l+1): h=h+b.raw(b.org,k,h)
        return h
    def cod(l,h):
        for k in (2*l,2*l+1): h=h+B.cod(k)(h)
        return h
    return Net(b.N//2,org,cod,b.H[::2],b.kl,True),B

if __name__=="__main__":
    _,w,net,kind,what=sys.argv[:5]; OUT.mkdir(exist_ok=True); fp=OUT/f"rv_pred_{net}_{kind}.npz"; ft=OUT/f"rv_true_{net}_{kind}.npz"
    if what=="truth": assert fp.exists(),"no prediction written: run predict and freeze it first"
    torch.set_grad_enabled(False); n,B=bench(net,kind); U,K=alone(n)
    if what=="predict":
        o=dict(K_alone=K); S0=drop_I(n); o["R_dropI"]=energy(n,S0); o["KL_dropI"]=n.kl(n.H[-1]+S0[-1])
        for m in ("self","iso"):
            G,Q,R,S=gains(n,m); br=bridges(n,G,Q,U,K,S0); o.update({f"{m}_G":G,f"{m}_Q":Q,f"{m}_R":R},**{f"{m}_KL_{k}":v for k,v in br.items()}); print(m,"Rhat_L",R[-1],br,flush=True)
        np.savez(fp,**o)
    else:
        rows,S=truth(n); G,Q=np.nan_to_num(col(rows,"G")),col(rows,"Q"); Rh=describe(rows); br=bridges(n,G,Q,U,K,drop_I(n)); KT=n.kl(n.H[-1]+S[-1])
        np.savez(ft,Rhat=Rh,R=energy(n,S),KL=KT,KL_true_direction_Rhat=floor_dir(n,S,Rh[-1]),**{"row_"+k:col(rows,k) for k in rows[0]},**{"KL_"+k:v for k,v in br.items()})
        print("KL",KT,"R_L",rows[-1]["R_out"],"Rhat_L (fed by the assembled pass)",Rh[-1],br,flush=True)
