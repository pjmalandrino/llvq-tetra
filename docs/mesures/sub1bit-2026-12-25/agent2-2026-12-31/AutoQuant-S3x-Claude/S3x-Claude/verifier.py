"""Rejouer le choix à partir des 308 prix agrégés du dossier, sans dépôt ni modèle."""
from pathlib import Path
from hashlib import sha256
import csv
import json
import numpy as np
from robust import robust, fractions
from check import bill

HERE = Path(__file__).resolve().parent
def run():
    if not __debug__:
        raise RuntimeError("Réactiver les assertions Python.")
    keys=('qk','vo','mlp')
    names=('S1','S3','REP')
    bits=np.full((84,4),-1,dtype=np.int64)
    prices={name:np.full((84,4),np.nan) for name in names}
    choices={}
    with (HERE/'prix-308.csv').open(encoding='utf-8',newline='') as f:
        for record in csv.DictReader(f):
            i=3*int(record['bloc'])+keys.index(record['groupe'])
            j=int(record['indice'])
            assert 0<=i<84 and 0<=j<(3 if i%3==0 else 4) and (i,j) not in choices
            choices[i,j]=json.loads(record['niveau'])
            bits[i,j]=int(record['bits'])
            for name in names:
                prices[name][i,j]=float(record[name])
    assert len(choices)==308 and bits[:,1].sum()+425984==427198208
    x,g,_,diag=robust(prices,bits,427198208-425984,np.ones(84,int))
    picked=[choices[i,int(j)] for i,j in enumerate(x)]
    rows=[dict(q=picked[i][0],k=picked[i][1],c=picked[i+1],n=picked[i+2]) for i in range(0,84,3)]
    payload=json.dumps(rows,indent=0).encode('utf-8')
    assert bill(rows)==427143296==bits[np.arange(84),x].sum()+425984
    assert payload==(HERE/'candidates'/'S3_ROBUST.json').read_bytes()
    assert sha256(payload).hexdigest()=='36a6b49938cc7f3f67fad11e28f80153ec31bca5d2955daa1e164cb164e99272'
    print('OK — 308 options, 84 groupes, 28 blocs, 427 143 296 bits. Table identique à l’octet près.')
    print('Fractions des gains de score estimés',fractions(g,x))
    print('Minimum',diag['min'])
if __name__=='__main__':
    run()
