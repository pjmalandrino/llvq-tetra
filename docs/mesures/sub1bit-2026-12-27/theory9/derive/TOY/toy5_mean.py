"""Linear map, isotropic coder, stream with a common mean of energy share m; the constant b is removed at the clean stream and kept.
formula: c = 1/s, r2 = [m(1-1/s)^2 + (1-m+tau2)/s^2]/(1-m), s^2 = 1+tau2."""
from common import *
D=512;n=4000;mu=torch.zeros(D);mu[0]=1
for m in (0,.3,.6,.9):
    h=torch.randn(n,D)*((1-m)/D)**.5+mu*m**.5
    for t2 in (.1,.5,1.5):
        x,y=rms(h),rms(h+torch.randn(n,D)*(t2/D)**.5); dl=torch.randn(D,D); e,f=x@dl.T,y@dl.T; b=e.mean(0); c,r=cr(e-b,f-b); s=(1+t2)**.5; print("m",m,"tau2",t2,"measured c r2",round(c,3),round(r,3),"formula",round(1/s,3),round((m*(1-1/s)**2+(1-m+t2)/s**2)/(1-m),3))
