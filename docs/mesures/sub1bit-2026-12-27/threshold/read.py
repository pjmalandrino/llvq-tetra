"""Judge T, X lines. usage: read.py model [prefix]. Writes groups.csv, cross.csv, matrices.csv. Rules: PREDICT-T.md."""
import sys,csv,itertools,numpy as np; from pathlib import Path
S=Path(__file__).resolve().parent; w=sys.argv[1]; pre=sys.argv[2] if len(sys.argv)>2 else ""; CO=("r4","r3","g3i0","one1"); CR=("r3","g3i0","one1"); NB=10000; med=np.median
Z={c:np.load(S/f"d/{pre}{w}_{c}.npz") for c in CO}; R2={}; T={}; FC={}; rows=[]
for c in CO:
    for (k,nm,s,v),r,u in zip(Z[c]["keys"],Z[c]["rows"],Z[c]["sums"]):
        u=u.sum(1); k,s=int(k),float(s); R2[(c,k,nm,s,v)]=u[2]/u[0]; T[(c,k)]=r[0]/s**2; FC[(c,k)]=r[4]; rows.append([w,c,k//2,"MLP" if k%2 else "attention",nm,s,v]+[f"{x:.6g}" for x in (r[0],r[1],u[1]/u[0],u[2]/u[0],1+u[2]/u[0]-2*u[1]/u[0],r[4])])
ks=sorted({k for _,k in T}); BL={1:[k for k in ks if k%2],0:[k for k in ks if k%2==0]}; NMZ={1:"MLP",0:"attention"}; n=len(BL[1]); assert len(BL[0])==n
IB=np.random.default_rng(0).integers(0,n,(NB,n))                                   # the same blocks for MLP, attention and all coders
def LQ(c,z,s,v="raw",nm="d"): a=np.array([R2[(c,k,nm,s,v)] for k in BL[z]]); b=np.array([R2[(c,k,"-"+nm,s,v)] for k in BL[z]]); return (a-b)/2,(a+b)/2-1
def ci(x): x=x[~np.isnan(x)]; return f"[{np.percentile(x,2.5):.3g}, {np.percentile(x,97.5):.3g}]" if len(x) else "[]"
def nmed(a,ax=-1):                                                                 # median over the groups with a value
    with np.errstate(all="ignore"): import warnings; warnings.simplefilter("ignore"); return np.nanmedian(a,ax)
def rk(x): x=np.asarray(x,float); o=np.argsort(x); r=np.empty(len(x)); r[o]=np.arange(len(x)); return np.array([r[x==v].mean() for v in x])
def sp(a,b): a,b=rk(a),rk(b); return float(np.corrcoef(a,b)[0,1]) if a.std()*b.std()>0 else float("nan")
def verdict(name,point,draws,txt=""):
    f=float(np.mean(draws)); print(f"{name:14s} {'HOLDS' if point and f>=.9 else 'FAILS' if not point and f<=.1 else 'NOT DECIDED (point: '+('holds' if point else 'fails')+')'} | bootstrap share holding {f:.2f} | {txt}")
print("groups:",n,"MLP and",n,"attention")
for v in ("raw","residual"):
    A={};SH={};PT={};PS={};QR={};LR={};L1={}
    for c in CO:
        for z in (1,0):
            L,Q=LQ(c,z,.25,v); a=np.where(Q>0,-.25*L/np.where(Q>0,Q,1),np.nan); L1_,Q1=LQ(c,z,1.,v); neg=(np.array([R2[(c,k,"d",1.,v)] for k in BL[z]])<1).astype(float)
            A[c,z]=nmed(a[IB]); PT[c,z]=float(nmed(a)); SH[c,z]=neg[IB].mean(1); PS[c,z]=neg.mean(); QR[c,z]=(med(Q1/Q),med((Q1/Q)[IB],1)); LR[c,z]=(med(L1_/L),med((L1_/L)[IB],1)); L1[c,z]=L1_
            sc=[LQ(c,z,s,v) for s in (.125,.25,.5,1.)]
            print(f"{v:8s} {c:4s} {NMZ[z]:9s} t {med([T[(c,k)] for k in BL[z]]):.4f} | a_c {PT[c,z]:.2f} {ci(A[c,z])} (Q>0 on {(Q>0).sum()}) | net<0 at 1: {int(neg.sum())}/{n} | Q1/Q.25 {QR[c,z][0]:.1f} {ci(QR[c,z][1])} L1/L.25 {LR[c,z][0]:.2f} {ci(LR[c,z][1])} | ratios of medians {med(Q1)/med(Q):.1f} {med(L1_)/med(L):.2f} | L pct "+" ".join(f"{100*med(x[0]):.2f}" for x in sc)+" | Q pct "+" ".join(f"{100*med(x[1]):.2f}" for x in sc)+f" | L(1)<0 {(L1_<0).sum()}/{n}, L(.25)<0 {(L<0).sum()}/{n}")
    CE=[(c,z) for c in CO for z in (1,0)]; print("--- lines, read on",v,"(the frozen reading)" if v=="raw" else "(beside)")
    ok=lambda q,l:(q>=12)&(q<=20)&(l>=2.5)&(l<=4.5); t1=sum(int(ok(QR[x][0],LR[x][0])) for x in CE); verdict("T1",t1>=6,sum(ok(QR[x][1],LR[x][1]).astype(int) for x in CE)>=6,f"{t1} cells of 8")
    o=lambda D,z:(D["one1",z]>D["r3",z])&(D["r3",z]>D["g3i0",z])
    for z in (1,0): verdict("T2 "+NMZ[z],bool(o(PT,z)),o(A,z),f"1 bit {PT['one1',z]:.2f}, r3 {PT['r3',z]:.2f}, g3i0 {PT['g3i0',z]:.2f}")
    verdict("T2",bool(o(PT,1)&o(PT,0)),o(A,1)&o(A,0)); t3=lambda D:(D["one1",1]>1.2)&(D["g3i0",1]<.8)&(D["r3",1]>.5)&(D["r3",1]<1.6); verdict("T3",bool(t3(PT)),t3(A),f"1 bit {PT['one1',1]:.2f} (>1.2) {np.mean(A['one1',1]>1.2):.2f}; g3i0 {PT['g3i0',1]:.2f} (<.8) {np.mean(A['g3i0',1]<.8):.2f}; r3 {PT['r3',1]:.2f} (.5 to 1.6) {np.mean((A['r3',1]>.5)&(A['r3',1]<1.6)):.2f}")
    q=lambda D,z:D["r4",z]/D["r3",z]; t4=lambda D:(q(D,1)>=.5)&(q(D,1)<=2)&(q(D,0)>=.5)&(q(D,0)<=2); verdict("T4",bool(t4(PT)),t4(A),f"MLP {q(PT,1):.2f} {ci(q(A,1))}, attention {q(PT,0):.2f} {ci(q(A,0))}")
    a0=[PT[x] for x in CE]; s0=[PS[x] for x in CE]; AA=np.array([A[x] for x in CE]).T; SS=np.array([SH[x] for x in CE]).T; hi=lambda a,s:all((not y>1.5 or b>2/3) and (not y<.7 or b<1/3) for y,b in zip(a,s)); rr=np.array([sp(a,s) for a,s in zip(AA,SS)])
    verdict("T5 rank",sp(a0,s0)>=.7,rr>=.7,f"rho {sp(a0,s0):.2f} {ci(rr)}"); verdict("T5 bands",hi(a0,s0),[hi(a,s) for a,s in zip(AA,SS)],"; ".join(f"{c} {NMZ[z]} {PT[c,z]:.2f} -> {PS[c,z]:.2f}" for c,z in CE)); verdict("T5",sp(a0,s0)>=.7 and hi(a0,s0),[x>=.7 and hi(a,s) for x,a,s in zip(rr,AA,SS)])
    f=lambda x:(x<0).mean(-1)>=2/3; verdict("T6",all(f(L1[c,1]) for c in CO),np.all([f(L1[c,1][IB]) for c in CO],0),", ".join(f"{c} {(L1[c,1]<0).sum()}/{n}" for c in CO))
    al={}
    for c in CO: aa=[]; [aa.append(np.where(Q>0,-.25*L/np.where(Q>0,Q,1),np.nan)) for L,Q in (LQ(c,z,.25,v) for z in (1,0))]; al[c]=(float(nmed(np.concatenate(aa))),nmed(np.concatenate([x[IB] for x in aa],1)))
    verdict("T7",al["one1"][0]>1 and al["g3i0"][0]<1,(al["one1"][1]>1)&(al["g3i0"][1]<1),f"all groups: 1 bit a_c {al['one1'][0]:.2f} {ci(al['one1'][1])} (assembled r2 .44, a .5 b/w container), g3i0 {al['g3i0'][0]:.2f} {ci(al['g3i0'][1])} (assembled 1.16)")
    if v=="raw": PTraw=PT; Araw=A
print("--- X5, X6: common and own part of d, scale .25"); X5={};x5p={};x5b={};x6p=[];x6b=[]
for v in ("raw","residual"):
    x5p={};x5b={};x6p=[];x6b=[]
    for c in CO:
        for z in (1,0):
            Ld,Lc,Lo=(LQ(c,z,.25,v,nm)[0] for nm in ("d","com","own")); e=np.abs(Ld-Lc-Lo)/np.abs(Ld)
            if z: x5p[c]=med(e)<.2; x5b[c]=med(e[IB],1)<.2
            x6p.append((Lo<0).mean()>=2/3); x6b.append((Lo[IB]<0).mean(1)>=2/3); print(f"{v} {c} {NMZ[z]} energy of the common part {med([FC[(c,k)] for k in BL[z]]):.3f} | L pct d {100*med(Ld):.3f} common {100*med(Lc):.3f} own {100*med(Lo):.3f} | additivity gap {med(e):.3f} {ci(med(e[IB],1))} | own<0 {(Lo<0).sum()}/{n} common<0 {(Lc<0).sum()}/{n} d<0 {(Ld<0).sum()}/{n}")
    verdict("X5 "+v,all(x5p.values()),np.all(list(x5b.values()),0),str({c:bool(x) for c,x in x5p.items()})); verdict("X6 "+v,all(x6p),np.all(x6b,0))
print("--- cross-coder, scale .25, raw; C = -L/t, rows upstream, columns coded"); cr=[]; M={}
for z in (1,0):
    X=np.full((3,3,n),np.nan)
    for i,u in enumerate(CR):
        cs={tuple(a):b.sum(1) for a,b in zip(Z[u]["ck"],Z[u]["cs"])}
        for j,g in enumerate(CR):
            for q_,k in enumerate(BL[z]):
                a,b=(R2[(u,k,"d",.25,"raw")],R2[(u,k,"-d",.25,"raw")]) if u==g else [x[2]/x[0] for x in (cs[(str(k),u,g,"1")],cs[(str(k),u,g,"-1")])]; t=T[(u,k)]*.0625; X[i,j,q_]=-(a-b)/2/t; cr.append([w,u,g,k//2,NMZ[z]]+[f"{y:.6g}" for y in (t,a,b,(a-b)/2,(a+b)/2-1,(a-b)/2/t)])
    M[z]=X
def split(C):                                                                      # C: ...,3,3 -> sums of squares mu a b gamma
    mu=C.mean((-1,-2),keepdims=True); a=C.mean(-1,keepdims=True)-mu; b=C.mean(-2,keepdims=True)-mu; g=C-mu-a-b; return np.stack([9*mu[...,0,0]**2,3*(a**2).sum((-1,-2)),3*(b**2).sum((-1,-2)),(g**2).sum((-1,-2))],-1)
for z in (1,0):
    X=M[z]; C=med(X,-1); CB=np.moveaxis(med(X[:,:,IB],-1),-1,0); sv=lambda c:(lambda s:s[...,0]**2/(s**2).sum(-1))(np.linalg.svd(c,compute_uv=False)); P,PB=split(C),split(CB); cen=lambda p:p[...,1:]/p[...,1:].sum(-1,keepdims=True); pb=split(np.moveaxis(X,-1,0)); NM="" if z else " attention"
    print(NMZ[z],"median matrix",dict(zip(CR,C.round(2).tolist())),"negative L groups",[[int((X[i,j]>0).sum()) for j in range(3)] for i in range(3)]); print("  shares mu a b gamma",(P/P.sum()).round(4).tolist(),"centred a b gamma",cen(P).round(3).tolist(),"| by block, centred, median",med(cen(pb),0).round(3).tolist(),"range",cen(pb).min(0).round(2).tolist(),cen(pb).max(0).round(2).tolist(),"mu share by block",round(float(med(pb[:,0]/pb.sum(1))),3))
    verdict("X1"+NM,bool((C>0).all()),(CB>0).all((1,2))); verdict("X2"+NM,bool((C.argmax(0)==2).all()),(CB.argmax(1)==2).all(1)); verdict("X3"+NM,bool(sv(C)>=.9),sv(CB)>=.9,f"{sv(C):.4f}"); verdict("X3b"+NM,bool(cen(P)[2]<.2),cen(PB)[:,2]<.2,f"{cen(P)[2]:.3f} {ci(cen(PB)[:,2])}"); verdict("X4"+NM,bool(P[2]>P[1]),PB[:,2]>PB[:,1],f"a {cen(P)[0]:.3f} b {cen(P)[1]:.3f}")
print("--- matrices"); TY=("q","k","v","gate","up"); G={}; mr=[]
for c in CO:
    for (k,t),x in zip(Z[c]["mk"],Z[c]["mv"]): G.setdefault((c,t),[]).append(x); mr.append([w,c,int(k)//2,t]+[f"{y:.6g}" for y in x])
def ac(x):                                                                         # token sums, blocks with a positive even term; inf if under half of the blocks have one
    p=x[:,3]>0; a=np.where(p,-x[:,2]/np.where(p,x[:,3],1),np.nan); return a
AC={};ACb={};RR={};RB={}
for (c,t),x in G.items():
    x=np.array(x); a=ac(x); ab=a[IB]; cnt=(~np.isnan(a)); AC[c,t]=float(nmed(a)) if cnt.mean()>=.5 else np.inf; ACb[c,t]=np.where((~np.isnan(ab)).mean(1)>=.5,nmed(ab),np.inf); RR[c,t]=med(x[:,0]); RB[c,t]=med(x[:,0][IB],1); print(f"{c} {t}: median R {RR[c,t]:.2f} {ci(RB[c,t])} | matrix a_c {AC[c,t]:.2f} (even term > 0 on {cnt.sum()}), token median a_c {med(x[:,1]):.2f} | group a_c {PTraw[c,int(t in ('gate','up'))]:.2f}")
rm={c:med(np.concatenate([np.array(G[c,t])[:,0] for t in ("gate","up")])) for c in CO}; rb={c:med(np.concatenate([np.array(G[c,t])[:,0][IB] for t in ("gate","up")],1),1) for c in CO}
verdict("X7",rm["g3i0"]>rm["r3"]>rm["one1"],(rb["g3i0"]>rb["r3"])&(rb["r3"]>rb["one1"]),", ".join(f"{c} {rm[c]:.2f} {ci(rb[c])}" for c in CO)); verdict("X8",rm["one1"]<1 and rm["g3i0"]>1.5,(rb["one1"]<1)&(rb["g3i0"]>1.5))
cl=[(c,t) for c in CO for t in TY]; g0=[PTraw[c,int(t in ("gate","up"))] for c,t in cl]; GB=np.array([Araw[c,int(t in ("gate","up"))] for c,t in cl]).T; AB=np.array([ACb[x] for x in cl]).T; s0=sp([AC[x] for x in cl],g0); sb=np.array([sp(a,g) for a,g in zip(AB,GB)]); verdict("X9",s0>=.6,sb>=.6,f"rho {s0:.2f} {ci(sb)} over {len(cl)} cells")
if not pre:
    for f,h,r in (("groups.csv","model coder block group displacement scale version t t_mean c r2 I2 common_share",rows),("cross.csv","model upstream coded block group t r2_plus r2_minus L Q L_over_t",cr),("matrices.csv","model coder block matrix R a_c_token_median odd_sum even_sum lambda_h_sum lambda_d_weighted",mr)):
        with open(S/f,"w",newline="") as g: x=csv.writer(g); x.writerow(h.split()); x.writerows(r)
