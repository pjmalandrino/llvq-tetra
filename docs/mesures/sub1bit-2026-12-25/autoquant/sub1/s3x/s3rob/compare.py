"""Re-read one Mac evaluation file. Use the same seed 0, teacher, tokenizer, sequence order, and F / C4 policy."""
from pathlib import Path
import numpy as np,sys,json
def load(path):
    with np.load(path,allow_pickle=False) as t:return dict(t)
def check(path,ref):
    z=load(path)
    meta=json.loads(path.with_suffix('.json').read_text())
    for lot in ('F','C4'):
        assert meta[lot]['sha256']==ref[lot]['sha256'] and meta[lot]['windows']==44
        for feat in ['ce','ce0','kl','top1']:
            v=z[lot+'_'+feat]
            assert v.shape==(44,) and np.isfinite(v).all()
        assert np.all((z[lot+'_top1']>=0)&(z[lot+'_top1']<=1))
        assert abs(meta[lot]['kl']-z[lot+'_kl'].mean())<1.e-6
    return z
def ci(x):
    rng=np.random.default_rng(20261231)
    idx=rng.integers(len(x),size=(4000,len(x)))
    lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5])
    return np.array([x.mean(),lo,hi])
def compare(file,sub):
    base=sub/'build/eval'
    ref=json.loads((base/'HAND_s0.json').read_text())
    labs=['HAND','S2','S3']
    rows={n:check(base/f'{n}_s0.npz',ref) for n in labs}
    rows['candidate']=check(file,ref)
    for k in ('F','C4'):
        print(k,'KL, PPL, top1 percent')
        for n,r in rows.items():
            np.testing.assert_allclose(r[k+'_ce0'],rows['HAND'][k+'_ce0'],rtol=0.,atol=1.e-4)
            print(n,*(round(x,6) for x in [r[k+'_kl'].mean(), np.exp(r[k+'_ce'].mean()),100*r[k+'_top1'].mean()]))
    d={}
    for n in labs:
        print('candidate minus',n,'point and 95 percent paired window intervals')
        for lot in ('F','C4'):
            for feat in ('kl','ce','top1'):
                field=lot+'_'+feat; raw=rows['candidate'][field]-rows[n][field]
                delta=ci(raw*(100 if feat=='top1' else 1))
                print(field,delta.round(6))
                d[n,field]=delta
    mid=(rows['S3']['F_kl'].mean()+rows['S2']['F_kl'].mean())/2
    print('midpoint',mid)
    rules={'F KL beats S3':d['S3','F_kl'][2]<0.,'F KL below midpoint':rows['candidate']['F_kl'].mean()<mid,
           'F top1 lower bound vs S2 > -0.5 pp':d['S2','F_top1'][1]>-.50,
           'C4 KL upper bound vs S3 < +0.020':d['S3','C4_kl'][2]<.020,
           'C4 top1 lower bound vs S3 > -0.5 pp':d['S3','C4_top1'][1]>-.50}
    for k,v in rules.items():print(k,bool(v))
    print('prioritize replication if all true',all(rules.values()))
    print('F KL upper bound vs S2 < 0',bool(d['S2','F_kl'][2]<0.))
    if all('arc_kl' in r for r in rows.values()):
        print('ARC, 300 existing questions, diagnostic only')
        for n,r in rows.items():
            assert r['arc_kl'].shape==(300,)
            np.testing.assert_allclose(r['arc_logp0'],rows['HAND']['arc_logp0'],atol=1.e-4)
            print(n,'KL letters',round(r['arc_kl'].mean(),6),'accuracy',round(r['arc_correct'].mean(),5))
if __name__=='__main__':compare(Path(sys.argv[1]),Path(sys.argv[2]))
