import numpy as np
a=np.load('smoke/restore.npz')['restore'].mean(1)[:9];z=np.load('smoke/restore2.npz');d=np.load('/Users/pjmalandrino/llvq-sub1bit-runs/theory10/derive2/X/inplace.npz');t=(d['base'].astype(float).mean(-1)[:,:1]-d['kl'].astype(float).mean(-1)[:,0]).mean(0)[:9]
print('groups: blocks 0, 1, 2 x (q+k, v+o, MLP)\nbefore',a.round(3));print('after ',z['restore'].mean(1)[:9].round(3));print('TRUE  ',t.round(3)); print('base KL before',np.load('smoke/restore.npz')['base_kl'].round(3),'after',z['base_kl'].round(3))
