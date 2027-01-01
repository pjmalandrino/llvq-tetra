import numpy as np,sys
# S1,S2,S3: alpha = odd slope of c at s=.25; I2/t ; p
for b in sys.argv[1:]:
    R=np.load(f"TOY/real_b{b}.npy")
    for z,n in ((1,"MLP"),(0,"att")):
        g=lambda v,s:R[(R[:,0]%2==z)&(R[:,1]==v)&(R[:,2]==s)]
        a,m,sh,i=g(0,.25),g(1,.25),g(2,.25),g(5,.25); t=a[:,3]; ms=g(3,.25)
        od=(m[:,5]-a[:,5])/2; al=od/np.sqrt(t); osh=(ms[:,5]-sh[:,5])/2
        I=lambda q:(1+q[:,6]-2*q[:,5])/q[:,3]
        print(b,n,"t1 %.4f alpha/sqrt t %.4f"%(np.median(t)*16,np.median(al)),"odd share of 1-c %.2f"%np.median(od/(1-a[:,5])),"| odd shuffled / odd real %.2f"%(np.median(abs(osh))/np.median(abs(od))),"| I2/t real,minus,shuf,iso",*[round(float(np.median(I(q))),2) for q in (a,m,sh,i)],"| sd over groups of ln ratio shuf/real %.2f iso/real %.2f"%(np.log(I(sh)/I(a)).std(),np.log(I(i)/I(a)).std()),"| groups with odd>0 %d/%d"%((od>0).sum(),len(od)),"| 2*odd_c vs odd_r2 (theorem: 1) %.2f"%np.median((m[:,6]-a[:,6])/2/(2*od)))
