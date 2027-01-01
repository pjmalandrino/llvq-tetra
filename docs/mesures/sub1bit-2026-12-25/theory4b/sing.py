import numpy as np,sys
np.set_printoptions(precision=3,suppress=True,linewidth=220)
for w in sys.argv[1:]:
    z=np.load(f"inject_{w}.npz"); p=np.load(f"prof_{w}.npz"); N=len(z["C"]); R1=z["R1"]; K=z["K1"]; d=np.diag(z["C"])
    t=z["all_true"]; Rj=t[:,1]+t[:,2]+2*t[:,3]; Rm=(lambda t:t[:,1]+t[:,2]+2*t[:,3])(z["mlp_true"]); Ra=(lambda t:t[:,1]+t[:,2]+2*t[:,3])(z["attn_true"])
    cum=np.nansum(np.where(np.isnan(R1),0,R1),0); i=np.arange(1,N,N//8)
    print(w,"site",i); print(" joint R   ",Rj[i]); print(" sum single",R1.sum(0)[i] if not np.isnan(R1).any() else cum[i]); print(" ratio     ",(Rj/cum)[i],"final",(Rj/cum)[-1])
    print(" mlp ratio ",(Rm/R1[1::2].sum(0))[i],(Rm/R1[1::2].sum(0))[-1]," attn",(Ra/R1[::2].sum(0))[i],(Ra/R1[::2].sum(0))[-1])
    print(" KL/finalR singles mlp",(K/R1[:,-1])[1::2]); print(" attn",(K/R1[:,-1])[::2]); print(" iso",(p["K"][0]/p["R"][0][:,-1])[1::2])
    print(" S",K.sum(),K[1::2].sum(),K[::2].sum()," S/sumR",K.sum()/R1[:,-1].sum(),K[1::2].sum()/R1[1::2,-1].sum(),K[::2].sum()/R1[::2,-1].sum(),"joint KL/R",[z[q+"_true"][-1,-1]/r[-1] for q,r in (("all",Rj),("mlp",Rm),("attn",Ra))])
    print(" D fresh sum",d.sum(),"mlp",d[1::2]); print(" attn",d[::2])
    print(" k iso pred ratio", np.exp(np.median(np.log(K/(d*p["K"][0]/p["D"])))), np.std(np.log(K/(d*p["K"][0]/p["D"]))))
