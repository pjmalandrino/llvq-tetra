import json,sys,statistics
a=json.load(open(sys.argv[1]))['answers']; b=json.load(open(sys.argv[2]))['answers']
ka={(x['set'],x['round'],x['id']):x for x in a}; kb={(x['set'],x['round'],x['id']):x for x in b}
same=0; n=0
for k in sorted(set(ka)&set(kb)):
    n+=1; e=(ka[k]['thinking'],ka[k]['content'])==(kb[k]['thinking'],kb[k]['content']); same+=e
    if not e: print('DIFFERENT',k)
print(f'{same} of {n} answers equal')
# ratio per kind, round by round (B over A)
kinds=['reasoning','code','chat','edit']
rounds=sorted({k[1] for k in set(ka)&set(kb) if k[1]>0})
for kind in kinds:
    rs=[]
    for r in rounds:
        va=[ka[k]['eval_count']/(ka[k]['eval_duration']/1e9) for k in ka if k[1]==r and ka[k]['kind']==kind]
        vb=[kb[k]['eval_count']/(kb[k]['eval_duration']/1e9) for k in kb if k[1]==r and kb[k]['kind']==kind]
        if va and vb: rs.append(statistics.mean(vb)/statistics.mean(va))
    if rs: print(f'{kind:9s} x{statistics.median(rs):.3f} [{min(rs):.3f}, {max(rs):.3f}] rounds {", ".join(f"{x:.3f}" for x in rs)}')
