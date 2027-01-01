"""Motivated two- and three-constant forms, N the number of coded groups. u = damage-weighted mean of sqrt|delta| (sat: |delta|/(|delta|+.2)). All forms tried are printed."""
from fitk import *
def extra(s,geo):
    k=geo[:,0].astype(int); w=s[k]/s[k].sum(); d=geo[:,5]-geo[:,1]; return dict(N=len(k)/55,sq=w@np.sqrt(np.abs(d)),sat=w@(np.abs(d)/(np.abs(d)+.2)),satp=w@(np.maximum(d,0)/(np.maximum(d,0)+.2)),satn=w@(np.maximum(-d,0)/(np.maximum(-d,0)+.2)),e2=w@geo[:,5],lnS=np.log(s[k].sum()))
import fitk; f0=fitk.feats; fitk.feats=lambda s,g:{**f0(s,g),**extra(s,g)}
D=fitk.dev(); U=[d for d in D if d[1]!="rtn2"]; y=np.log([d[3]/d[2]["S"] for d in U]); G=lambda n:np.array([d[2][n] for d in U]); N_=G("N"); one=np.ones(len(y)); mod=np.array([d[0] for d in U]); kd=np.array([d[1] for d in U])
F={"constant":[one],"N":[N_],"1, sq":[one,G("sq")],"N, N sq":[N_,N_*G("sq")],"1, sat":[one,G("sat")],"N, N sat":[N_,N_*G("sat")],"1, sq, lnS":[one,G("sq"),G("lnS")],"N, N sq, lnS":[N_,N_*G("sq"),G("lnS")],"1, sat, lnS":[one,G("sat"),G("lnS")],"N, N sat, lnS":[N_,N_*G("sat"),G("lnS")],"N, N satp, N satn, lnS":[N_,N_*G("satp"),N_*G("satn"),G("lnS")],"N, N sat, e2":[N_,N_*G("sat"),G("e2")],"1, |delta|":[one,G("adl")]}
for n,X in F.items():
    X=np.stack(X,1); out=[]
    for g in (np.arange(len(y)),mod,kd):
        e=np.zeros(len(y))
        for v in set(g): t=g==v; e[t]=y[t]-X[t]@np.linalg.lstsq(X[~t],y[~t],rcond=None)[0]
        out.append(round(float(100*np.mean(np.abs(np.exp(-e)-1))),1))
    c=np.linalg.lstsq(X,y,rcond=None)[0]; print(f"{n:26s} left out: arm, model, kind {out} coefficients {np.round(c,3)}")
