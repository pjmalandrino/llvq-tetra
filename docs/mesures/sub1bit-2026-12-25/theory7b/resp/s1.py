"""singles and amplitudes. usage: s1.py q|p"""
from blib import *
w=sys.argv[1]; b=Bench(w); N=b.N; ML=list(range(1,N,2)); AT=list(range(2,N,2)); say(w,"start",len(b.f)); r={}
b.load(AT+[0],"x"); at=np.zeros(N); 
for k in [0]+AT: at[k]=b.single(k,1.)
say("attention: A0",at[0],"others",at[1:].sum())
for kind in ("neurons","product","rdel","gaus","rdelr","gausr","mirror"):
    b.load(ML,kind); a=np.ones(N); K=np.zeros(N)
    for k in ML:
        if kind in("neurons","product"): K[k]=b.single(k,1.)
        else: sg=-1. if kind=="mirror" else 1.; a[k],K[k]=solve(lambda x:b.single(k,sg*x),r["K_neurons"][k],.65 if kind=="rdel" else 1. if kind!="gaus" else .8); a[k]*=sg
    r["K_"+kind],r["a_"+kind]=K,a; q=K[ML]/r["K_neurons"][ML]; say(kind,"S_mlp",round(K.sum(),4),"S'",round(K.sum()+at[1:].sum(),4),"over neurons min max",np.round([q.min(),q.max()],3),"amp",np.round(a[ML],2).tolist()); np.savez(O/f"s1_{w}.npz",at=at,**r)
