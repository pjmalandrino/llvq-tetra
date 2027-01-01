import numpy as np,sys
np.set_printoptions(precision=3,suppress=True,linewidth=200)
for w in sys.argv[1:]:
    z=np.load(f"inject_{w}.npz"); p=np.load(f"prof_{w}.npz"); n=len(z["C"])//2; N=2*n
    for nm in ("all","mlp","attn"):
        a,b=z[nm+"_true"],z[nm+"_frozen"]; sel=np.arange(N) if nm=="all" else np.arange(1 if nm=="mlp" else 0,N,2)
        print(w,nm,"KL",a[-1,-1].round(3),b[-1,-1].round(3)); q=np.array_split(np.arange(N),8)
        gi=np.diag(p["R"][0],1)/p["D"]; gn=np.diag(p["R"][1],1)/p["D"]
        gm=lambda x:[np.exp(np.nanmean(np.log(x[i]))).round(3) for i in q]
        with np.errstate(all="ignore"):
            print("  gain true ",gm(a[:,1]/a[:,0])); print("  gain froz ",gm(b[:,1]/b[:,0])); print("  gain iso  ",gm(np.r_[np.nan,gi])," nat",gm(np.r_[np.nan,gn]))
            print("  |F|2/|f|2 ",gm(np.where(a[:,4]>0,a[:,2]/a[:,4],np.nan))); print("  cos(F,f)  ",[np.nanmean((a[:,5]/np.sqrt(a[:,2]*a[:,4]))[i]).round(3) for i in q])
            print("  cos(T,F) t",[np.nanmean((a[:,3]/np.sqrt(a[:,1]*a[:,2]))[i]).round(3) for i in q]); print("  cos(T,f) f",[np.nanmean((b[:,3]/np.sqrt(b[:,1]*b[:,2]))[i]).round(3) for i in q])
            print("  sum fresh true",np.nansum(a[:,2]).round(3),"cross",(2*np.nansum(a[:,3])).round(3),"sum fresh frozen",np.nansum(b[:,2]).round(3),"cross",(2*np.nansum(b[:,3])).round(3))
    C=z["C"]; c=C/np.sqrt(np.diag(C))[:,None]/np.sqrt(np.diag(C)); L=np.arange(N)
    for nm,i in (("mlp",L[3::2]),("attn",L[2::2])): s=c[np.ix_(i,i)]; o=~np.eye(len(i),dtype=bool); print(w,nm,"mean stream cosine",s[o].mean().round(4),"neighbour",np.diag(s,1).mean().round(3),"far(>8)",np.mean([np.diag(s,j).mean() for j in range(9,len(i))]).round(4))
    if "K1" in z: print("S",z["K1"].sum(),"mlp",z["K1"][1::2].sum(),"attn",z["K1"][::2].sum())
