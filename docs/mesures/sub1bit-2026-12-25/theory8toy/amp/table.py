import re,os,math
F=lambda p,l:float(re.search(p,l)[1])
print('| net | V | pmax>.9 | factor .6 | factor 1.2 | energy .6 | chi joint .6 | forgetting share | exp(Q^)-1 over Z | in place | kappa rep N / R at S/C .25 | R/N |\n|---|---|---|---|---|---|---|---|---|---|---|---|')
for n in 'base base_s1 tied sup lag rich copy base400 copy300 d12 d24 sharp sharp12 sharp12_s1 sharp24 combo post post_s1 nonorm nonorm_s1'.split():
    p=n+'.amp2.log'
    if not os.path.exists(p): continue
    t=open(p).read().splitlines(); g=lambda k:[l for l in t if k in l]
    a,b=(g('moved sum 0.6')+[None])[0],(g('moved sum 1.2')+[None])[0]; c=g(' C '); o=g('S/C 0.25'); pl=g('place')
    if not c: continue
    Z=F(r'factor ([\d.]+)',a)*F(r'sum ([\d.]+)',a); q=F(r'rebuilt ([\d.]+)',a)
    r=re.search(r'rep N ([\d.]+) R ([\d.]+)',o[0]) if o else None
    print(f"| {n} | {F(r' V ([\d.]+)',c[0]):.2f} | {F(r'pmax>.9 ([\d.]+)',c[0]):.2f} | {F(r'factor ([\d.]+)',a):.2f} | {F(r'factor ([\d.]+)',b):.2f} | {F(r'energy ([\d.]+)',a):.2f} | {F(r'chi joint ([\d.]+)',a):.2f} | {F(r'share of Q ([\d.]+)',a):.2f} | {math.expm1(q)/Z:.2f} | {F(r'factor ([\d.]+)',pl[0]):.2f} | "+(f"{r[1]} / {r[2]} | {float(r[2])/float(r[1]):.2f} |" if r else ' | |'))
