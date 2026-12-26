import numpy as np
# global stage: final against starting excess; law fitted on the 0.6B only
q0=np.array([2.077,1.440,1.064,.604,.273]);q1=np.array([1.416,1.044,.806,.492,.237]);s0=np.array([2.539,1.784,1.360,.801]);s1=np.array([1.739,1.256,.992,.628])
Q0=np.array([2.0905,1.57168,1.21137,.73922,.35264]);Q1=np.array([1.483,1.167,.94116,.599,.313]);H0=np.array([2.33237,1.75369,1.39989,.85501]);H1=np.array([1.70632,1.29285,1.06159,.68194])
for n,a,b,c,d in (("val excess",q0,q1,s0,s1),("held-out KL",Q0,Q1,H0,H1)):
    p=np.polyfit(np.log(a),np.log(b),1); print(n,"0.6B: final =",np.exp(p[1]).round(3),"start^",p[0].round(3),"resid",(b/np.exp(np.polyval(p,np.log(a)))-1).round(3),"| SmolLM2 measured/law",(d/np.exp(np.polyval(p,np.log(c)))-1).round(3))
S={"q":np.array([2.921,2.030,1.479,.860]),"s":np.array([2.833,1.963,1.432,.831])}
print("KL0/S q",(Q0[:4]/S["q"]).round(3),"smol",(H0/S["s"]).round(3),"ratio",((H0/S["s"])/(Q0[:4]/S["q"])).round(3)); print("CE/KL q",(q0/Q0).round(3),"smol",(s0/H0).round(3),"ratio",((s0/H0)/(q0/Q0)[:4]).round(3))
