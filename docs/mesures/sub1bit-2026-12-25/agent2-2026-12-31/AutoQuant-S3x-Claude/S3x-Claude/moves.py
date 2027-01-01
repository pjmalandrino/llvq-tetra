"""Diagnostic post hoc. Four combinations of the operator and the codes on four train windows."""
from diagnose import *
def detail(root):
 cfg,a,t,z,R,L=fetch(root); b=a['size']; s=a['kl']
 m2=root.parents[1]/'theory10/derive2/M2'
 z4,z8=[load(m2/k) for k in ('lr_16_4.npz','lr2.npz')]
 x=t['S3']
 pairs=[(0,27),(3,27),(4,27),(1,27),(23,27)]
 d={n:np.concatenate([z4[n+'_V'],z8[n+'_V']],axis=-1).reshape(84,8) for n in ('HAND_LR','ISO_REAL','REP_LR')}
 d.update(ISO_LR=z4['ISO_LR_V'].reshape(84,4),HAND_REAL=R[:,:8])
 solve=lambda q:optimize(q,b,cfg['cap_bits']-cfg['fixed_bits'],t['HAND'])
 s2=price(s.mean(-1),R.mean(1));s3=price(s.mean(-1),L.mean(1))
 for name,p in [('S1',s.mean(-1)),('S2',s2),('S3',s3)]:
  print(name,pairs,np.round([gains(p,x,swap(x,3*i+2,83)) for i,_ in pairs],6))
 for beg,end in [(0,4),(4,8),(0,8)]:
  print('windows',beg,end-1)
  for n,V in d.items():
   if V.shape[1]<end: continue
   h=V[:,beg:end].mean(1)
   pp=price(s[:,:,beg:end].mean(-1),h)
   y=solve(pp)
   print(n,'swap',np.round([gains(pp,x,swap(x,3*i+2,83)) for i,_ in pairs],5),'S2 proxy gained vs S3, levels final',round(gains(s2,x,y),6),y[-3:])
 rep=d['REP_LR'].mean(1)
 for n,p in predict(s.mean(-1),rep).items():
  y=solve(p)
  print('8 REP slopes, 16 S1 windows',n,'S2 proxy gain',round(gains(s2,x,y),6), 'changes',sum(y!=x),'final levels',y[-3:])
 print('4 ->27: other selectors')
 for n in ['S3','S1','geom','typegeom','avg','sec']:
  p=predict(s.mean(-1),L.mean(1))[n]
  print(n,round(gains(p,x,swap(x,14,83)),7))
if __name__=='__main__':detail(Path(sys.argv[1]))
