"""Generate (do not run) the REP-only CPU pass from two pinned files. For the original Mac environment."""
from pathlib import Path
import hashlib,sys,ast
def checked(path,digest):
    raw=path.read_bytes().replace(b'\r\n',b'\n')
    if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError(f'wrong revision {path}')
    return raw.decode()
def generate(root,out):
    d=root/'theory10/derive2/M2'
    a=checked(d/'m2.py','208171f2a8cbd200b9abff180e6a66c55e0ffd4285dfddcb9e59015d923fd424')
    b=checked(d/'lr.py','cbf4fa842458930dfecb51058a976d5ba1e7b980b3ef1ddedc45314ca4b5c247')
    # Never import the original m2.py or lr.py on startup. They also load the baseline.
    a=a[a.index('from common import'):a.index('def codes_hand()')]+a[a.index('class Put:'):a.index('def kl1(')]
    b=b[b.index('NC,NP='):b.index('def real(')]
    b=b.replace('NC,NP=int(sys.argv[1]),int(sys.argv[2]);','NC,NP=16,8;').replace(' H=codes_hand();','')
    header="""# Generated using PR 73 6e57f294. CPU only. Output is a new path.
import sys,os,hashlib,time
from pathlib import Path
os.environ['PRICE_DEV']='cpu'
os.environ['PRICE_TEST']='0'
start_time=time.monotonic()
prices=Path.home()/'llvq-sub1bit-runs/autoquant/sub1/prices'
assert hashlib.sha256((prices/'common.py').read_bytes().replace(bytes([13,10]),bytes([10]))).hexdigest()=='83660dff580f93ea4eb7e4d2aebca967eae2ef0650cef2429428ddd29bb5dcfb'
assert (prices/'windows.json').is_file()
sys.path.insert(0,str(prices))
dest=Path(sys.argv[1]).resolve()
if dest.exists():raise FileExistsError(dest)
"""
    tail="""
REP_A,REP_W,history=fit(I,True)
vals=[]
for win in range(NP):
    _,v,_=predict(REP_W,REP_A,win)
    vals.append(v)
V=np.stack(vals,-1)
assert V.shape==(28,3,8) and np.isfinite(V).all()
with dest.open('xb') as f:np.save(f,V,allow_pickle=False)
print('REP only, elapsed',time.monotonic()-start_time,'seconds',dest)
"""
    s=header+a+'\n'+b+tail
    compile(s,'generate_rep.py','exec')
    for bad in ['codes_hand','/recon','R.npz','HAND','REAL','L.npz','def real','from m2','from lr']:
        assert bad not in s,bad
    with out.open('x') as f:f.write(s)
    print('Generated only, check on Mac before using',out.name)
if __name__=='__main__':generate(Path(sys.argv[1]),Path(sys.argv[2]))
