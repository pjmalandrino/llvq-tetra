# P7: output errors injected in place, or moved to another sequence (same position), singles and joint
from toyM import *
def sites(n0,err,i):  # clean output error of group i on the original stream
    st={}
    def hk(j,h,y):
        if j==i: st['h']=h; st['y']=y
        return y
    net(X,hk); m=assemble(err,[float(j==i) for j in range(G)]); return m.f[i](net.n[i](st['h']))-st['y']
if __name__=='__main__':
  for kind,lev in (('N',dict(m=40,r=10,ra=18)),('P',dict(m=40,r=10,ra=18)),('N',dict(m=8,r=3,ra=6)),('P',dict(m=8,r=3,ra=6))):
   err=[build(i,kind,lev) for i in range(G)]; f=[sites(net,err,i) for i in range(G)]
   mv=[torch.roll(x,int(np.random.randint(1,len(X))),0) for x in f]
   for i0 in (0,2):
    for nm,ff in (('inplace',f),('moved',mv)):
        s=[klx(logp(net,hook=lambda j,h,y,i=i:y+ff[i] if j==i else y)).mean().item() for i in range(i0,G)]
        q=logp(net,hook=lambda j,h,y:y+ff[j] if j>=i0 else y); Z=klx(q).mean().item(); l,L=lamLN(q)
        print(kind,lev,'from group',i0,nm,f'sum {sum(s):.3f} joint {Z:.3f} ratio {Z/sum(s):.3f} F/S {F_(sum(s))/sum(s):.3f} lam {l:.3f} Z/lam {Z/l:.2f} L/Z {L/Z:.2f}',flush=True)
