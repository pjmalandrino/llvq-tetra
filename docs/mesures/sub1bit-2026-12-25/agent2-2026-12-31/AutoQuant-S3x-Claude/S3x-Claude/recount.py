"""Recount for PR 73 6e57f294. CPU, reads only the stored tables. Does not import the repo."""
import numpy as np, json, hashlib, sys, re, pathlib
from pathlib import Path
from scipy.stats import spearmanr
def check_seals(root):
 d=root/'s3x/pilot'
 for p in (d/'SEAL.sha256',d/'SEAL-2.sha256',d/'TABLES.sha256',root/'prices/ALLOCATIONS.sha256'):
  n=0
  for line in p.read_text().splitlines():
   m=re.fullmatch(r'([a-f0-9]{64})  (.+)',line)
   if not m: continue
   path=(p.parent/m[2]).resolve()
   assert path.is_relative_to(root.resolve()) and hashlib.sha256(path.read_bytes()).hexdigest()==m[1],path
   n+=1
  assert n>0
  print(p.name,n,'OK')
def load(p):
 with np.load(p,allow_pickle=False) as t:return dict(t)
def array(table,opt):
 rows=json.loads(table.read_text())
 return np.array([[next(n for n,cell in enumerate(opt['levels'][k]) if cell['level']==level) for k,level in zip(('qk','vo','mlp'),([r['q'],r['k']],r['c'],r['n']))] for r in rows]).ravel()
def fetch(p):
 pr=p/'prices';d=p/'s3x/pilot'; a=load(pr/'s1.npz')
 o=json.loads((p/'design/options.json').read_text())
 hw=a['hand']
 assert np.all(hw==1)
 t=dict(HAND=hw,**{n:array(pr/f'alloc_{n}.json',o) for n in ('S1','S2','S3','X')},**{n:array(d/f'tables/{n}.json',o) for n in ('S2vo','PAIRvo','SOLOvo','ORIGvo','FROZENvo')})
 z={n:load(p/f'build/eval/{n}_s0.npz') for n in ('HAND','S2','S3','X')}
 z.update({n:load(d/f'eval/{n}.npz') for n in ('S2vo','PAIRvo')})
 for n in z:
  for lot in ['F','V20']:
   assert np.allclose(z['HAND'][lot+'_ce0'],z[n][lot+'_ce0'],atol=1.e-4)
 r=load(pr/'R.npz')['R'].reshape(84,16);l=load(pr/'L.npz')['L'].reshape(84,16)
 return o,a,t,z,r,l
def price(s,w):
 return (s/s[:,1:2]-1)*np.maximum(w,.01*np.median(w))[:,None]
def totals(p,x):return p[np.arange(len(x)),x]
def ci(d,n=4000):
 i=np.random.default_rng(20261231).integers(0,len(d),(n,len(d)))
 return np.array([d.mean(),*np.percentile(d[i].mean(1),[2.5,97.5])])
def metrics(p):
 check_seals(p)
 o,a,t,z,r,l=fetch(p);s=a['kl'].mean(2)
 ps=dict(S1=s-s[:,1:2],S2=price(s,r.mean(1)),S3=price(s,l.mean(1)))
 print('levels, prediction of gain, F measured gain and ratios')
 for k,x in t.items():
  g={n:-totals(px,x).sum() for n,px in ps.items()}
  bits=o['fixed_bits']+totals(a['size'],x).sum()
  assert bits<=o['cap_bits']
  print(k,bits,' '.join(f'{n} {v:+.6f}' for n,v in g.items()),end=' ')
  if k in z and k!='HAND':
   y=ci(z['HAND']['F_kl']-z[k]['F_kl'])
   print('actual',y.round(6),'ratio actual/S2',np.r_[y[0]/g['S2'],np.sort(y[1:]/g['S2'])].round(4),'S3',round(y[0]/g['S3'],3))
  else:print()
 for u,v in [('PAIRvo','S2vo'),('S3','S2'),('S2','HAND'),('PAIRvo','HAND'),('S2vo','HAND'),('S3','HAND'),('X','HAND')]:
  print(u,'minus',v,'S2 price',sum(totals(ps['S2'],t[u])-totals(ps['S2'],t[v])))
  for k in ['F','V20','C4']:
   if k+'_kl' not in z[u]:continue
   print(k,'KL, CE, agreement (pp)',[ci((z[u][k+c]-z[v][k+c])*b).round(6).tolist() for c,b in [('_kl',1),('_ce',1),('_top1',100)]])
 print('disagreement decomposition of S2 price at S3 minus S2 (NOT final performance)')
 y=totals(ps['S2'],t['S3'])-totals(ps['S2'],t['S2'])
 print('by block/type',np.round(y.reshape(-1,3)*1000,3))
 print('by type',y.reshape(-1,3).sum(0),'by depth',y.reshape(4,21).sum(1))
 print('by level for VO, arm Spearman and decisions')
 loc=load(p/'s3x/pilot/local.npz')
 for k in ('','N'):
  v=loc['err'+k].mean(-1);v[:2]+=loc['err1'+k][:2];v-=v[:,1:2].copy()
  for j,name in enumerate(loc['arms']):
   print(name+k,'diff to PAIRvo',np.sum(t[name+'vo']!=t['PAIRvo']) if not k else 'na','Spearman at each fixed nonhome level',np.round([spearmanr(v[:,m,j],v[:,m,3]).statistic for m in [0,2,3]],3))
 print('ARC: exact head decomposition on published letter scores only')
 for u,v in [('S2','HAND'),('S3','HAND'),('S3','S2'),('X','HAND')]:
  def logp(x):return x-np.logaddexp.reduce(x,axis=1)[:,None]
  q0=logp(z[v]['arc_logp0']); q=logp(z[v]['arc_logp']); q1=logp(z[u]['arc_logp'])
  assert np.allclose(q0,logp(z[u]['arc_logp0']),atol=1e-4)
  lin=((np.exp(q0)-np.exp(q))*(q1-q)).sum(1);curv=(np.exp(q)*(q-q1)).sum(1)
  gain=z[v]['arc_kl']-z[u]['arc_kl']
  assert abs(lin-curv-gain).max()<5.e-5
  print(v,'to',u,'linear, divergence, gain',*[round(x.mean(),6) for x in (lin,curv,gain)],'max_err',abs(lin-curv-gain).max())
if __name__=='__main__':metrics(Path(sys.argv[1]))
