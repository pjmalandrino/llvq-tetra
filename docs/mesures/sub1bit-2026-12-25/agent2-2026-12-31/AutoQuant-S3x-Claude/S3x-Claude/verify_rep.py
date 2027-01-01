"""Verify CPU reproduction of the repaired LR field. Stores no measurements."""
from pathlib import Path
import numpy as np,sys
def verify(root,name):
    d=root/'theory10/derive2/M2'
    a=[]
    for f in ('lr_16_4.npz','lr2.npz'):
        with np.load(d/f,allow_pickle=False) as t:a.append(t['REP_LR_V'])
    ref=np.concatenate(a,axis=2)
    v=np.load(name,allow_pickle=False)
    assert ref.shape==v.shape==(28,3,8)
    print('max abs',abs(v-ref).max(),'relative rms',np.linalg.norm(v-ref)/np.linalg.norm(ref))
    np.testing.assert_allclose(v,ref,atol=1.e-6,rtol=1.e-4)
if __name__=='__main__':verify(Path(sys.argv[1]),Path(sys.argv[2]))
