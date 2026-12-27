"""usage: meas.py coder(r3|g3)  -> m_<coder>.pt : own displacement d of that coder; errors of r3, g3 and a random twin of r3 read under it."""
from glib import *
from torch.func import jvp
import pickle
cd=sys.argv[1]; C=torch.load("coders.pt"); t0=time.time(); MS=slice(0,NMS); FT=slice(NMS,None); n1=NFT*(T-1); RID=(1e-5,1e-4,1e-3,1e-2,1e-1,1.); gen=torch.Generator().manual_seed(1)
flat=lambda x:x[:,1:].reshape(-1,D)
def ridge(u,v,center=True):           # as shuffle/probe.py, fit windows only
    mu,mv=(u[:n1].mean(0),v[:n1].mean(0)) if center else (torch.zeros(D),torch.zeros(D)); u,v=u-mu,v-mv; A=(u[:n1].T@u[:n1]).double(); B=(v[:n1].T@u[:n1]).double(); ev,U=torch.linalg.eigh(A); BU=B@U; best=None
    for r in RID:
        Z=((BU/(ev.clamp_min(0)+r*ev.mean()))@U.T).float(); E=float((v[n1:]-u[n1:]@Z.T).square().sum())
        if best is None or E<best[0]: best=(E,Z)
    return best[1],mu,mv,1-best[0]/float(v[n1:].square().sum())
S=lambda x:float(x[:,1:].double().sum())
def renorm(x,dn): x=x*dn/x.norm(dim=-1,keepdim=True).clamp_min(1e-9); x[:,0]=0; return x
h=W["model.embed_tokens.weight"][XM].clone(); d=torch.zeros_like(h); A=torch.zeros_like(h[MS]); B=A.clone(); AD=A.clone(); rows=[]
GL=((.5-.15**.5,5/18),(.5,8/18),(.5+.15**.5,5/18))
with torch.no_grad():
  for k in range(2*NB):
    w0=[W[n] for n in names(k)]; g=FB(k,h,w0); q=h.norm(dim=-1,keepdim=True); m=slice(None)
    if k>1:
        R=dict(k=k); dn=d.norm(dim=-1,keepdim=True); hM,dM,qM=h[MS],d[MS],q[MS]; t=((dn/q)**2)[MS][:,1:]; R["t_med"],R["t_mean"]=float(t.median()),float(t.mean())
        tw=[]
        for M,Q in zip(w0,C[k]["r3"]): tw.append(M+torch.cat([e.square().mean(1,keepdim=True).sqrt()*torch.randn(e.shape,generator=gen) for e in (Q-M).split(128,1)],1))
        W1={"r3":C[k]["r3"],"g3":C[k]["g3"],"tw":tw}
        # components of d on the measured windows
        Zh,mh,md,Rh=ridge(flat((h/q)[FT]),flat((d/q)[FT])); dH=((hM/qM-mh)@Zh.T)*qM; dmean=md*qM; R["R_d_from_h"]=Rh
        r=(d/q)[MS][:,1:].reshape(-1,D); oth=torch.zeros_like(dM); oth[:,1:]=r[torch.randperm(len(r),generator=gen)].view(NMS,T-1,D); oth=renorm(oth,dn[MS]); iso=renorm(torch.randn(dM.shape,generator=gen),dn[MS])
        # full-size versions on all windows, for refits
        of=torch.zeros_like(d); of[MS]=oth; rf=(d/q)[FT][:,1:].reshape(-1,D); of[FT,1:]=rf[torch.randperm(len(rf),generator=gen)].view(len(d)-NMS,T-1,D); of=renorm(of,dn); isf=renorm(torch.randn(d.shape,generator=gen),dn); isf[MS]=iso
        comps={"d":dM,"h":(hM*dM).sum(-1,keepdim=True)/qM**2*hM,"A_T":A,"B_T":B,"A_D":AD,"B_D":dM-AD,"H":dH,"mean":dmean,"rest":dM-dH-dmean,"other":oth,"iso":iso}
        for c in comps.values(): c[:,0]=0
        R["closure"]=float((A+B-dM).norm()/dM.norm()); R["norm"]={c:float(((v/qM)[:,1:]).square().sum()/((dM/qM)[:,1:]).square().sum()) for c,v in comps.items()}
        ip=lambda G,E:{c:2*S(G*v)/E for c,v in comps.items()}   # predicted slope of r2 at s=0, by component
        R["wh"]=S((h[MS]*0+1)[...,:1]/qM**2)
        # clean-network energies: |y|^2 (white S), |u|^2 (activity read by the last matrix)
        def grad(f):
            with torch.enable_grad(): x=hM.clone().requires_grad_(); l=f(x); G,=torch.autograd.grad(l,x)
            return float(l),G
        def tapL(j):
            def f(x): tap=[]; F(k,x,w0,tap); return .5*((tap[j]/qM)[:,1:]).square().sum()
            return f
        for j,nm in ((0,"white"),(1,"act")): l,G=grad(tapL(j)); R[nm]=ip(G,2*l)
        gn=g/q; disp={"d":d,"-d":-d,"other":of,"-other":-of,"iso":isf}
        F_={}   # clean answers under displacement, cached
        def cl(nm,s):
            if (nm,s) not in F_: F_[nm,s]=FB(k,h+s*disp[nm],w0)
            return F_[nm,s]
        for ec,w1 in W1.items():
            Q=R[ec]={}; own=ec==cd
            e0=(FB(k,h,w1)-g)/q; Z,mu,mv,Q["R0"]=ridge(flat(gn[FT]),flat(e0[FT])); eps0=e0[MS]-mv-(gn[MS]-mu)@Z.T; K={"raw":S(e0[MS]**2),"res":S(eps0**2)}; Q["K"]=K; x0={"raw":e0[MS],"res":eps0}
            # raw gradient
            l,G=grad(lambda x:.5*(((F(k,x,w1)-F(k,x,w0))/qM)[:,1:]).square().sum()); Q["raw"]=ip(G,2*l); Q["gh"]=float(((G*hM).sum(-1).abs()/(G.norm(dim=-1)*hM.norm(dim=-1)).clamp_min(1e-30))[:,1:].max()); Q["gh_slope"]=2*S(G*hM)/(2*l); Q["epsnorm"]=float((EPS/(hM.square().mean(-1)+EPS))[:,1:].mean())
            ti=(G*dM).sum(-1)[:,1:].reshape(-1)*2; Ei=(e0[MS]**2).sum(-1)[:,1:].reshape(-1); Q["tok"]=(Ei.numpy(),ti.numpy()); G_raw=G
            # fixed-map gradient
            l,G=grad(lambda x:((F(k,x,w1)-F(k,x,w0)-F(k,x,w0)@Z.T)/qM*eps0)[:,1:].sum()); Q["fix"]=ip(G,K["res"])
            # finite differences and refitted residual
            SS=[("d",.1),("-d",.1),("d",.25),("-d",.25),("d",1.),("-d",1.),("other",.25),("-other",.25),("iso",.25),("iso",1.)] if own else [("d",.25),("-d",.25)]
            Q["fd"]={}
            for nm,s in SS:
                a=cl(nm,s); b=FB(k,h+s*disp[nm],w1); e1=(b-a)/q; Ga=(a-g)/q; Zp,_,_,_=ridge(flat(Ga[FT]),flat((e1-e0)[FT]),False); y={"raw":e1[MS],"res":eps0+(e1-e0)[MS]-Ga[MS]@Zp.T}; y["fix"]=eps0+(e1-e0)[MS]-Ga[MS]@Z.T
                for v in y: xx=x0["raw" if v=="raw" else "res"]; Kv=S(xx**2); Q["fd"][nm,s,v]=(S(xx*y[v])/Kv,S(y[v]**2)/Kv)
                if (nm,s)==("d",.25): l,G=grad(lambda x:((F(k,x,w1)-F(k,x,w0)-F(k,x,w0)@Zp.T)/qM*eps0)[:,1:].sum()); Q["res_g"]=ip(G,K["res"])
            # single matrices that read the stream: S = gam dW'dW gam
            rd=(0,1,2) if k%2==0 else (0,1); Q["S"]={}
            for j in rd:
                dW=w1[j]-w0[j]; f=lambda x,dW=dW:.5*(((rms(x,gam(k))@dW.T)/qM)[:,1:]).square().sum(); l,Gs=grad(f); o=ip(Gs,2*l); s_h=2*l/D/R["wh"]; sbar=float((dW*gam(k)).square().sum()/D)
                for nm,s in (("iso",1.),("d",.25),("-d",.25),("d",1.)): o["fd",nm,s]=float(f(hM+s*disp[nm][MS]))/l-1
                Hy=hM/qM; tk=((hM+disp["iso"][MS]).square().sum(-1)/qM[...,0]**2-1); o["ratio"]=sbar/s_h; o["cosG"]=S(Gs*G_raw)/(S(Gs**2)*S(G_raw**2))**.5; Q["S"][j]=o
                w2=list(w0); w2[j]=w1[j]; e=lambda x:S(((F(k,x,w2)-F(k,x,w0))/qM)**2); E=e(hM); o["alone"]=(E/K["raw"],e(hM+.25*dM)/E-1,e(hM-.25*dM)/E-1)
            w2=list(w0); w2[-1]=w1[-1]; e=lambda x:S(((F(k,x,w2)-F(k,x,w0))/qM)**2); E=e(hM); Q["last"]=(E/K["raw"],e(hM+.25*dM)/E-1,e(hM-.25*dM)/E-1)
        rows.append(R); del F_
    # advance
    w1=C[k][cd] if k>0 else w0; a=FB(k,h+d,w0); y=FB(k,h+d,w1); e=(y-a)/q
    if k>0:
        Z,mu,mv,_=ridge(flat((a/q)[FT]),flat(e[FT])); hM,dM,qM=h[MS],d[MS],q[MS]; ex=(mv+((a/q)[MS]-mu)@Z.T)*qM; ex[:,0]=0; rs=e[MS]*qM-ex
        JA=JB=0; f=lambda x:F(k,x,w0)
        if k>1:
            for u,wt in GL: JA=JA+wt*jvp(f,(hM+u*dM,),(A,))[1]; JB=JB+wt*jvp(f,(hM+u*dM,),(B,))[1]
        A=A+JA+ex; B=B+JB+rs; A[:,0]=0; B[:,0]=0
        inc=(y-g)/q; Zd,mu,mv,_=ridge(flat((g/q)[FT]),flat(inc[FT])); AD=AD+(mv+((g/q)[MS]-mu)@Zd.T)*qM; AD[:,0]=0
    d=d+y-g; d[:,0]=0; h=h+g
    if k%6==1: print(k,round(time.time()-t0),flush=True)
    if k==3 and len(sys.argv)>2: break
torch.save(rows,f"m_{cd}{'_t' if len(sys.argv)>2 else ''}.pt"); print("DONE",round(time.time()-t0))
