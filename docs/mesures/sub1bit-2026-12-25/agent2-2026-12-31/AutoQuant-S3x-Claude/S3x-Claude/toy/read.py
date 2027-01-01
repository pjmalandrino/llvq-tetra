import numpy as np,csv,sys
data=list(csv.DictReader(open(sys.argv[1])))
assert len(data)==480
ids=list(range(84000,84048))
def x(n,k):
 rows=[r for r in data if r['name']==n]
 assert list(map(int,(r['seed'] for r in rows)))==ids
 assert all(sum(map(int,r['alloc']))==8 for r in rows)
 return np.array([float(r[k]) for r in rows])
i=np.random.default_rng(20261231).integers(0,len(ids),size=(20000,len(ids)))
def ci(v):return np.array([v.mean(), *np.quantile(v[i].mean(1),[.025,.975])]).round(6)
print("mean KL and teacher agreement")
for n in dict.fromkeys(r['name'] for r in data):
 print(n,ci(x(n,'kl')),ci(x(n,'agreement')*100))
print("advantage of first over second, nat then pp")
for a,b in [('geom','S3'),('geom','S2'),('geom','S1'),('finite','S3'),('finite','fixed'),('end','finite'),('end','S2')]:
 d=x(b,'kl')-x(a,'kl')
 print(a,b,ci(d),ci(100*(x(a,'agreement')-x(b,'agreement'))),sum(d>0),sum(d==0),sum(d<0))
