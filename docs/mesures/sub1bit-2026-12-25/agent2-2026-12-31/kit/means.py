"""Reproduit les moyennes du tableau de la note. Unité = réseau, 12 graines par bras."""
import csv
from statistics import mean
with open('level.csv') as f:
    rows=list(csv.DictReader(f))
with open('heads.csv') as f:
    heads={(r["seed"],r["arm"]):r for r in csv.DictReader(f)}
keys=['level','isolated','gap','gapG','gapD','gap_head','gap_internal']
print('arm',*keys)
for arm in ('mask','gain','round'):
    r=[{k:float(v) for k,v in {**a,**heads[(a['seed'],arm)]}.items() if k!='arm'}
         for a in rows if a['arm']==arm]
    assert len({a['seed'] for a in r})==len(r)==12
    for a in r:
        assert abs(a['gap']-sum(a[k] for k in keys[3:]))<1e-8
    print(arm,*(f"{mean(a[k] for a in r):+.8f}" for k in keys))
