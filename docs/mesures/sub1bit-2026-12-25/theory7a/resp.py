"""resp.py w c : sources and response separated. group writes g(h+d) + eps e(h) + eta [e(h+d) - e(h)]"""
from lib7 import *
w,c=sys.argv[1:3]; N=Net(w,c,stride=4); G=[k for k in N.G if k!=(0,"attn")]; e0={}
h=N.st[0]
for k in N.G:
    if k[1]=="attn": h=N.st[k[0]]
    o=N.out(k,h,False)
    if k in G: e0[k]=(N.out(k,h,True)-o).half()
    h=h+o
def F(eps,eta):
    h=N.st[0]
    for L in range(N.n):
        for g in("attn","mlp"):
            k=(L,g)
            if k not in e0: o=N.out(k,h,False)
            elif eta==1.: o=N.out(k,h,True)+(eps[k]-1.)*e0[k]
            else:
                o=N.out(k,h,False)
                if eta: o=o+eta*(N.out(k,h,True)-o)
                o=o+(eps[k]-eta)*e0[k]
            h=h+o
        h[:,0]=N.first[L]
    return N.kl(N.fin(h))[0]
C=lambda v:{k:float(v) for k in G}
r=np.random.default_rng(5); D=[{k:float(x) for k,x in zip(G,r.choice([-1,1],len(G)))} for _ in range(8)]
for eta in (1.,0.,-1.):
    say(w,c,f"eta {eta}: source +1 {F(C(1),eta):.4f}, source -1 {F(C(-1),eta):.4f}"); x=[F(d,eta) for d in D]; say(f"   random sources {np.mean(x):.4f} se {np.std(x,ddof=1)/8**.5:.4f} sd {np.std(x,ddof=1):.4f} min {min(x):.3f} max {max(x):.3f}")
say("no source, eta 1 (compressed network fed nothing)",F(C(0),1.))
