import re,numpy as np
f=lambda p:open(p).read()
R=[]
for fn in ('toyM2_0.log','toyM3_0.log','toyM3_1.log'):
    for b in re.split(r'\n(?=N \{|P \{|P refit|posF)',f(fn).split('Traceback')[0]):
        if 'signs' not in b or 'refit' in b: continue
        g=lambda k:float(re.search(re.escape(k)+r' (-?[\d.]+)',b).group(1))
        raw,sg=[list(map(float,x.split())) for x in re.search(r'\]: raw (.*?) \| signs (.*)',b).groups()]
        R.append(dict(fn=fn,kind=re.search(r'([NP]) \{',b).group(1),S=g('S'),kap=g('k'),sat=g('sat/Se'),F=float(re.search(r' F/Se ([\d.]+)',b).group(1)),ls=g('lam_sat'),lu=g('lam_sum'),lp=raw and g('raw Z')/g('Z/lam'),c=g('sumL/S'),c3=g('predicted_by_Cor3a'),raw=raw,sg=sg,Zl=g('Z/lam'),
          pos=float(re.search(r'posF/Se ([\d.]+)',b).group(1)) if 'posF' in b else None))
A=lambda k:np.array([r[k] for r in R])
print('rows',len(R)); d=A('sat')/A('F')-1; print('sat/Se min %.2f max %.2f mean %.3f sd %.3f; |sat/F0-1|<=8%%: %d, rms %.3f'%(A('sat').min(),A('sat').max(),A('sat').mean(),A('sat').std(),(abs(d)<=.08).sum(),(d**2).mean()**.5))
K=np.array([r['raw'][0] for r in R]);B=np.array([r['raw'][2] for r in R]);U=np.array([r['raw'][1] for r in R]); print('all-plus/S min %.2f max %.2f mean %.2f sd %.2f; Bhat/KL ratio-1 max %.3f, within 10%%: %d'%(K.min(),K.max(),K.mean(),K.std(),abs(B/K-1).max(),(abs(B/K-1)<=.1).sum()))
print('units, signs, mean and sd over rows [KL, -ln(1-KL/J), Bhat, -ln(1-lam), N]:',np.array([r['sg'] for r in R]).mean(0).round(3),np.array([r['sg'] for r in R]).std(0).round(3))
q=A('ls')/A('lu'); print('lam_sat/lam_sum',q.round(2),'within 10%%: %d'%(abs(q-1)<=.1).sum(),'within 35%%: %d'%(abs(q-1)<=.35).sum()); print('lam_sat/lam_plus',(A('ls')/A('lp')).round(2))
print('Cor3a/meas',(A('c3')/A('c')).round(2))
p=[r for r in R if r['pos']]; print('posF closer: %d of %d'%(sum(abs(r['sat']-r['pos'])<abs(r['sat']-r['F']) for r in p),len(p)))
m={};
for r in R: m.setdefault((r['fn'],),[]).append((r['kind'],r['kap'],r['sat']))
print({k:[('P-N kappa_raw %.2f sat %.2f'%(b[1]-a[1],b[2]-a[2])) for a,b in zip(v[::2],v[1::2])] for k,v in m.items()})
for fn in ('toyM0.log','toyM1.log'):
    z=[];n=0;h=0
    for l in f(fn).splitlines():
        for k in ('raw','rep'):
            x=re.search(k+r': Z [\d.]+ k [\d.]+ lam [-\d.]+ Z/lam (-?[\d.]+)',l)
            if x: z.append(float(x.group(1)))
        x=re.search(r'sat/Seven ([\d.]+) F/S ([\d.]+)',l)
        if x: n+=1; h+=abs(float(x[1])/float(x[2])-1)<=.08
    z=np.array(z); print(fn,'Z/lam (raw, rep) median %.2f min %.2f max %.2f within15%% %d of %d; signs law within 8%%: %d of %d'%(np.median(z),z.min(),z.max(),(abs(z/np.median(z)-1)<=.15).sum(),len(z),h,n))
