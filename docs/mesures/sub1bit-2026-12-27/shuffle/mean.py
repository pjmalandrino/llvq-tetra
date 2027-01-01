"""EXTRA, post hoc: odd part of c for d, d without its token mean (dc), shuffled dc (oc). usage: mean.py model coders. Residual, medians over groups."""
import sys,numpy as np; from pathlib import Path
S=Path(__file__).resolve().parent; w=sys.argv[1]
for c in sys.argv[2].split(","):
    z=np.load(S/f"d/mean_{w}_{c}.npz"); o={}
    for (k,nm,s,ver),r,u in zip(z["keys"],z["rows"],z["sums"]): v=u.sum(1); o[(int(k),nm,float(s),ver)]=(v[1]/v[0],r[0],r[4])
    for zz,n in ((1,"MLP"),(0,"attention")):
        ks=sorted({k[0] for k in o if k[0]%2==zz})
        for s in (.25,1.):
            P=lambda nm:np.median([-np.log(max(o[(k,nm,s,"residual")][0],1e-3))/np.log1p(o[(k,nm,s,"residual")][1]) for k in ks]); od=lambda a:np.median([(o[(k,"-"+a,s,"residual")][0]-o[(k,a,s,"residual")][0])/2 for k in ks])
            print(w,c,n,s,"share of |d|^2 in the token mean",round(float(np.median([o[(k,"d",s,"residual")][2] for k in ks])),3),"| p",{a:round(float(P(a)),2) for a in ("d","-d","dc","-dc","oc","-oc")},"| odd part of c",{a:round(float(od(a)),4) for a in ("d","dc","oc")})
