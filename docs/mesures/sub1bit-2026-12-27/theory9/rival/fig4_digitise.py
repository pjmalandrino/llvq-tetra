# Reads the vector paths of their figure 4. Input stream_1.txt = the decompressed page stream of img/fig4_source_propagation_new_wikitext_q50.pdf (arXiv source of 2608.08188).
import re,csv,math
s=open('stream_1.txt','rb').read().decode('latin1')
num=[];st=[(0,0)];rg=RG=None;gs=[];do=[];lines=[];cur=[]
for t in s.split():
    try: num.append(float(t)); continue
    except: pass
    if t=='q': gs.append((st[-1],rg,RG))
    elif t=='Q':
        if gs: x,rg,RG=gs.pop(); st[-1]=x
    elif t=='cm': st[-1]=(st[-1][0]+num[-2],st[-1][1]+num[-1])
    elif t=='rg': rg=tuple(num[-3:])
    elif t=='RG': RG=tuple(num[-3:])
    elif t=='Do': do.append((prev,st[-1]))
    elif t=='m': cur=[tuple(num[-2:])]
    elif t=='l': cur.append(tuple(num[-2:]))
    elif t=='S':
        if len(cur) in (27,35,39): lines.append(cur)
        cur=[]
    prev=t; num=[]
lg=lambda y,y0,y1,v0,v1: v0*(v1/v0)**((y-y0)/(y1-y0))
G=[[ (y-340.611895)/(553.515121-340.611895)*2 for x,y in l] for l in lines[:5]]
# d: ticks 129.3378=0.1, minor .2 at 172.364 
d=[[ .1*2**((y-129.337819)/(172.364343-129.337819)) for x,y in l] for l in lines[5:10]]
# e: .1 at 248.474174, .02 at 105.083704 (log: decade = ?)
dec=(248.474174-105.083704)/math.log10(5); print('e tick check .03:',.1*10**((141.208013-248.474174)/dec),' d check .05',.1*2**((86.311296-129.337819)/43.026524))
e=[[ .1*10**((y-248.474174)/dec) for x,y in l] for l in lines[10:15]]
pc=[(p,xy) for p,xy in do if 505<xy[0]<860 and 340<xy[1]<554]
from collections import Counter; print(Counter(p for p,_ in pc),len(pc))
names=['0.6B','1.7B','4B','8B','14B']; L=[28,28,36,36,40]
# panel c: x decade 118.765721, 1e-3 at 506.367532 ; y decade 71.48235, 1e-3 at 341.247056
C=[(1e-3*10**((x-506.367532)/118.765721),1e-3*10**((y-341.247056)/71.48235)) for p,(x,y) in pc if p.startswith('/')]
print(len(C)); i=0
if len(C)==sum(L): n=[x for x in L]
elif len(C)==sum(L)-5: n=[x-1 for x in L]
else: n=[x-1 for x in L]
W=csv.writer(open('/Users/pjmalandrino/llvq-sub1bit-runs/theory9/rival/fig4_digitised.csv','w')); W.writerow('model block_l G_l_global Rhat_global R_observed_global Rout_ch50_after_block Q_ch50'.split())
for k,m in enumerate(names):
    c=C[i:i+n[k]]; i+=n[k]; print('==',m,len(c))
    for j in range(L[k]-1):
        r=c[j+(len(c)-(L[k]-1))] if len(c)>=L[k]-1 else (float('nan'),)*2
        W.writerow([m,j+1]+['%.5g'%v for v in (G[k][j],r[0],r[1],d[k][j],e[k][j])])
        if k<1: print(j+1,'G %.4f Rhat %.5f R %.5f ch50 R %.4f Q %.4f'%(G[k][j],r[0],r[1],d[k][j],e[k][j]))
