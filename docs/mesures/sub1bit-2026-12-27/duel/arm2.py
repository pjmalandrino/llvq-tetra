"""One arm, one process: singles, fits, every contestant's prediction -> file and hash -> assembly on 32 train windows -> file and hash -> the joint on validation -> their quantities, d_law against d_true, I measured against predicted.
usage: arm.py q|s|l kind [seen]"""
from laws import *; kind=sys.argv[2]; SEEN=len(sys.argv)>3; tag=f"{w}_{kind}"; WD=SY/"windows"; fz=SY/f"PREDICT-{tag}.md"
assert SEEN or not (WD/f"truth_{tag}.npz").exists(); en=lambda x:float(x[:,1:].square().sum(-1).cpu().double().sum()); dot=lambda x,y:float((x*y)[:,1:].sum(-1).cpu().double().sum())
def freeze(name,text):
    (SY/name).write_text(text+f"\nWritten {date()}\n"); open(SY/"PREDICT.sha256","a").write(f"{sh(SY/name)}  {name}\n"); open(SY/"clock.txt","a").write(f"{date()} {name} frozen{' (SEEN arm: secondary, not a test)' if SEEN else ''}\n")
setarm(kind); WH=whash(); J=ceiling(); say(tag,"set; weights sha256",WH[:16],"ceiling",round(J,3)); sf=WD/f"singles_{w}_{kind}_{NW}.npz"; s=np.load(sf)["s"] if sf.exists() else singles(); S=s.sum(0); say("S'",round(S.mean(),4),"largest",round(s.mean(1).max(),4),int(s.mean(1).argmax())); P3=fit3(kind); say("fit3"); P4=fit4(); say("fit4")
D={}; KW={"Sp":S[None]}; EI=np.zeros((N,2))
for n in LAWS:
    r=[]
    for j in range(1 if n=="K0" else DR):
        x=torch.zeros_like(b.H[0])
        for k in range(N):
            if n=="v4" and j==0 and b.amp[k]!=0 and P4[k]["Qp"] is not None: _,mu,a,_,_,_=parts4(k,x,P4); EI[k]=en(mu),en(a)
            x=step(n,k,x,P3,P4,zk(k,j) if n!="K0" else None)
        b.kl(b.H[N]+x); r.append(b.last)
    KW[n]=np.array(r); say(n,KW[n].mean(1).round(4).tolist())
M={n:float(v.mean()) for n,v in KW.items()}; np.savez(WD/f"pred_{tag}.npz",s=s,J=J,EI=EI,EF=np.array([en(b.H[k+1]) for k in range(N)]),probe=np.array([P4[k]["probe"] if k in P4 and P4[k]["Qp"] is not None else np.zeros((4,3)) for k in range(N)]),**KW)
b1=2*((N//2)//3); a_,e_=EI[b1:].sum(1),0
freeze(fz.name,f"# PREDICT-{tag}: every contestant, before {'this process ran the assembly (arm SEEN before for other laws)' if SEEN else 'any assembled pass of this arm'}\nWeights sha256 {WH}. 32 validation windows, positions 1::4, means of {DR} draws (K0, S': none). Ceiling J {J:.4f}; scored if the joint is at most {J/2:.4f}.\n"+"\n".join(f"- {n}: {v:.4f} nat"+(f"  draws {KW[n].mean(1).round(4).tolist()}" if len(KW[n])>1 else "") for n,v in M.items())+f"\nV6, sign of (joint - S') predicted by v4: {'+' if M['v4']>M['Sp'] else '-'}.\nPer-window predictions, v4's predicted energy of I by group (EI: mean part, fresh part): windows/pred_{tag}.npz sha256 {sh(WD/f'pred_{tag}.npz')}.\nv4 groups clamped at the largest probe on validation: {sorted(FLAG)}.")
tr=trainassembly(); np.savez(WD/f"train_{tag}.npz",tr=tr); freeze(f"TRAIN-{tag}.md",f"# TRAIN-{tag}: the assembly on 32 TRAIN windows, frozen before the validation joint: {tr.mean():.4f} nat"); say("train assembly",round(tr.mean(),4))
assert whash()==WH and sh(fz) in (SY/"PREDICT.sha256").read_text()
# ---- the joint, with the laws' streams (first draw) recomputed beside it
z_=lambda:torch.zeros_like(b.H[0]); dT=z_(); dl={n:z_() for n in ("K0","F","v3","v4")}; GR=np.full((N,20),np.nan); CO={n:np.full((N,2),np.nan) for n in dl}; BL=np.full((N//2,14),np.nan)
for k in range(N):
    H=b.H[k]
    if k%2==0: d0,l0=dT,dl["v4"]
    if b.amp[k]!=0:
        I=ans(k,dT) if en(dT)>0 else z_(); C=fr(k); EF=en(b.H[k+1]); GR[k,:3]=en(I),en(C),EF
        if P4[k]["Qp"] is not None:
            _,mL,aL,_,cL,rL=parts4(k,dl["v4"],P4); G,mT,aT,eps,cT,rT=parts4(k,dT,P4); q=H.norm(dim=-1,keepdim=True); e1=(eps+I+G@P4[k]["Qp"].T)/q; e0=eps/q; ee=en(e0)
            GR[k,3:]=[en(mL),en(aL),en(mT),en(aT),dot(mL,I),dot(mT,I),cL,rL,cT,rT,dot(e0,e1)/ee,en(e1)/ee,tt(dT,H),tt(dl["v4"],H),en(eps),dot(mL,mT),en(G)]
    dn=z0(dT+cod(k)(H+dT)-(b.H[k+1]-H)); dl={n:step(n,k,x,P3,P4,zk(k,0) if n!="K0" else None) for n,x in dl.items()}; dT=dn
    for n,x in dl.items():
        if en(dT)>0 and en(x)>0: CO[n][k]=dot(x,dT)/(en(x)*en(dT))**.5,en(x)/en(dT)
    if k%2:
        l=k//2; H0,H1=b.H[k-1],b.H[k+1]; bl=lambda f,h:(lambda u:u+f(k,u))(h+f(k-1,h)); of=lambda j,u:b.raw(b.org,j,u); cf=lambda j,u:cod(j)(u); P_=z0(bl(of,H0+d0)-H1); C_=z0(bl(cf,H0)-H1); I_=dT-P_-C_; i4=dl["v4"]-z0(bl(of,H0+l0)-H1)-C_; f=en(H1)
        BL[l]=[en(d0)/en(H0),en(dT)/f,en(P_)/f,en(C_)/f,en(I_)/f,2*dot(P_,C_)/f,2*dot(P_,I_)/f,2*dot(C_,I_)/f,en(i4)/f,dot(i4,I_)/max(en(i4)*en(I_),1e-30)**.5,dot(C_,C_+I_)/en(C_),en(C_+I_)/en(C_),en(l0)/en(H0),en(dl["v4"])/f]
K=b.kl(b.H[N]+dT); jw=b.last.copy(); chk={n:(b.kl(b.H[N]+x),float(KW[n][0].mean())) for n,x in dl.items()}; assert all(abs(u/v-1)<2e-3 for u,v in chk.values()),chk
np.savez(WD/f"truth_{tag}.npz",joint=jw,GR=GR,GRc=np.array("E_I E_C E_F mL aL mT aT mL.I mT.I cL r2L cT r2T c_true r2_true t_true t_v4 E_eps mL.mT E_G".split()),BL=BL,BLc=np.array("R Rout Rprop Q RI PC PI CI RI_v4 cosI c_block e_block R_v4 Rout_v4".split()),**{"cos_"+n:v for n,v in CO.items()}); open(SY/"clock.txt","a").write(f"{date()} joint {tag} read\n")
say("JOINT",tag,round(K,4),"J/2",round(J/2,3),"SCORED" if K<=J/2 else "PLOTTED",{n:f"{100*(v/K-1):+.1f} %" for n,v in M.items()},"train",f"{100*(tr.mean()/K-1):+.1f} %","peak MPS GB",round(torch.mps.driver_allocated_memory()/2**30,1))
