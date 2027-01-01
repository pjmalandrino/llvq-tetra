"""Repartition of bits and post-hoc proxy scores. Measured quality is not inferred."""
from recount import *
def detail(root):
    o,a,t,z,R,L=fetch(root)
    v=array(Path(__file__).parent/'candidates/S3_ROBUST.json',o)
    print('All differences are candidate minus reference for bits.')
    for k in ['S3','S2','HAND']:
        d=(totals(a['size'],v)-totals(a['size'],t[k])).reshape(28,3)
        print(k,'bits over by type',d.sum(0),d.sum(),'section 0...6 onwards',d.reshape(4,21).sum(1))
        print('changes each type', [list(map(int,np.flatnonzero(r))) for r in d.T])
    p=price(a['kl'].mean(-1),R.mean(1))
    print('S2 proxy gain vs S3, by type', (totals(p,t['S3'])-totals(p,v)).reshape(28,3).sum(0))
    print('S2 proxy gain vs S3, MLP 27 alone',totals(p,t['S3'])[-1]-totals(p,v)[-1])
if __name__=='__main__':detail(Path(sys.argv[1]))
