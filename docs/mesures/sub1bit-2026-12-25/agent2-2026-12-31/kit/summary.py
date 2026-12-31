from statistics import median
import csv
rows=list(csv.DictReader(open('level.csv')))
hs={(x['seed'],x['arm']):x for x in csv.DictReader(open('heads.csv'))}
assert len(rows)==len(hs)==36
for arm in ('mask','gain','round'):
 data=[{k:float(v) for k,v in {**r,**hs[(r['seed'],arm)]}.items() if k!='arm'} for r in rows if r['arm']==arm]
 print(arm,'K-GAP positive',sum(r['gapK']>0 for r in data),'Kgap greater than |D|',sum(r['gapK']>abs(r['D']) for r in data),'Ggap+D negative',sum(r['gapG']+r['D']<0 for r in data))
 for k in ['level','gap','gapG','gapD','gapK','gap_head','gap_internal']:
    print(k,'median %.8f'%median(r[k] for r in data),'positive',sum(r[k]>0 for r in data))
 print('positive gap after removing K_head difference',sum(r['gap']-r['gap_head']>0 for r in data))
 print('abs gap_head > abs gap_internal',sum(abs(r['gap_head'])>abs(r['gap_internal']) for r in data))
