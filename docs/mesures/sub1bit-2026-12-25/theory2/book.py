"""KL bookkeeping from logs: at block l, K0=KL tail with dose 0, K*=chosen. fresh c_l=K0_l-K*_{l-1}, repair g_l=K*_l/K0_l."""
import re,sys,numpy as np
def rd(p):
    r=[]
    for s in open(p):
        m=re.search(r"dose ([\d.]+) \[([\d., ]+)\]",s)
        if m: k=[float(x) for x in m[2].split(",")]; r.append((float(m[1]),*k))
        m=re.search(r"block \d+ dose ([\d.]+): .*beta 0.0 ([\d.]+), beta 0.5 ([\d.]+), beta 1.0 ([\d.]+)",s)
        if m: r.append(tuple(map(float,m.groups())))
    return np.array(r)
for p in sys.argv[1:]:
    a=rd(p); K0=a[:,1]; Ks=a[:,1:].min(1); c=np.diff(np.r_[0,Ks],prepend=0)[1:] if 0 else K0-np.r_[0,Ks[:-1]]; g=Ks/K0
    n=len(a); tr=np.array([np.prod(g[l:]) for l in range(n)])
    print(p.split("/")[-1],"n",n,"final",Ks[-1].round(3),"sum fresh",c.sum().round(3),"sum repair",(K0-Ks).sum().round(3),"ratio",(Ks[-1]/c.sum()).round(3),"prod g",np.prod(g).round(3))
    print("  repair by third",[ (K0-Ks)[i].sum().round(3) for i in np.array_split(np.arange(n),4)],"fresh",[c[i].sum().round(3) for i in np.array_split(np.arange(n),4)])
