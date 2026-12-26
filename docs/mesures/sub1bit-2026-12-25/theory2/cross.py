import sys; sys.argv=["x"]
exec(open("theory2/book.py").read().split("for p in sys.argv")[0])
A={}
for k,p in (("q","theory/seqdose_q.log"),("s","theory/seqdose_s.log"),("z","Z0_Q06_b1.0.log")):
    a=rd(p);K0=a[:,1];Ks=a[:,1:].min(1);c=K0-np.r_[0,Ks[:-1]];g=Ks/K0;A[k]=(c,g)
    print(k,"g by quarter",[np.prod(x).round(3) for x in np.array_split(g,4)]," -ln g",np.round(-np.log(g),3))
def G(g): return np.array([np.prod(g[l:]) for l in range(len(g))])
for i in A:
  for j in A:
    c,_=A[i];g=G(A[j][1]); x=(np.arange(len(c))+.5)/len(c); X=(np.arange(len(g))+.5)/len(g)
    print("damage of",i,"repair of",j,(c*np.interp(x,X,g)).sum()/c.sum())
