"""Facts beside the lines: paired counts, share for -other. usage: facts.py models coders"""
from analyze import *
for w in sys.argv[1].split(","):
    for c in sys.argv[2].split(","):
        o=load(w,c)
        for z,n in ((1,"MLP"),(0,"attention")):
            ks=sorted({k[0] for k in o if k[0]%2==z})
            for s in (.25,1.):
                P={nm:np.array([o[(k,nm,s,"residual")]["p"] for k in ks]) for nm in KS}; i=np.random.default_rng(0).integers(0,len(ks),(NB,len(ks))); sh,_=share(P["d"],P["-other"],P["iso"]); b,_=share(P["d"][i],P["-other"][i],P["iso"][i]); b=b[~np.isnan(b)]
                print(w,c,n,s,f"n {len(ks)} | p(d)>p(iso) {(P['d']>P['iso']).sum()} | p(other)<p(d) {(P['other']<P['d']).sum()} | p(other)<p(iso) {(P['other']<P['iso']).sum()} | share by -other {float(sh):.2f} [{np.percentile(b,2.5):.2f}, {np.percentile(b,97.5):.2f}]")
