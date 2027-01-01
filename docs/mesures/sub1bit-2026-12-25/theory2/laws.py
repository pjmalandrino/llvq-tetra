import sys,numpy as np; sys.path.insert(0,"theory2"); from maps import M
st={("q","0.5"):2.077,("q","0.75"):1.440,("q","1.0"):1.064,("q","1.5"):.604,("s","0.5"):2.539,("s","0.75"):1.784,("s","1.0"):1.360,("s","1.5"):.801}
fi={("q","0.5"):1.4164,("q","0.75"):1.0441,("q","1.0"):.806,("q","1.5"):.492,("s","0.5"):1.739,("s","0.75"):1.256,("s","1.0"):.992,("s","1.5"):.628}
K=list(st); y=np.array([st[k] for k in K]); X=np.array([[M[k][0].sum(),M[k][1].sum()] for k in K])
W=1/y; b=np.linalg.lstsq(X*W[:,None],y*W,rcond=None)[0]; print("trained block = a S_mlp + b S_attn",b.round(3)); print({k:(round(float(p),3),round(float(p/s-1),3)) for k,p,s in zip(K,X@b,y)})
c=(X.sum(1)/y**1); print("one constant spread",(1/c).round(3))
for fam in "qs":
    i=[j for j,k in enumerate(K) if k[0]==fam]; bb=np.linalg.lstsq(X[i]*W[i,None],y[i]*W[i],rcond=None)[0]; print("fit on",fam,bb.round(3),"predict all",(X@bb/y-1).round(3))
print("1.7B",[float((np.array([M['17','1.0'][0].sum(),M['17','1.0'][1].sum()])@b).round(3))])
s=np.array([st[k] for k in K]+[.273]); f=np.array([fi[k] for k in K]+[.2365]); sh=1-f/s; print("global share",dict(zip(s.round(2),sh.round(3))))
A=np.c_[np.ones(len(s)),s]; c1=np.linalg.lstsq(A,sh,rcond=None)[0]; p=np.polyfit(np.log(s),np.log(f),1); q2=np.polyfit(np.log(s),np.log(f),2)
print("linear share",c1.round(3),"resid final",((1-A@c1)*s/f-1).round(3)); print("power",p.round(3),np.exp(p[1]).round(3),"resid",(np.exp(np.polyval(p,np.log(s)))/f-1).round(3),"quad",q2.round(3))
h=np.linalg.lstsq(np.c_[np.ones(len(s)),1/s],1/sh,rcond=None)[0]; print("hyperbolic share: ceiling",1/h[0],"half point",h[1]/h[0],"resid",((1-1/(h[0]+h[1]/s))*s/f-1).round(3))
