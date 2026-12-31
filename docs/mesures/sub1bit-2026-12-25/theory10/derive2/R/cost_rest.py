import json,sys
P="/Users/pjmalandrino/llvq-sub1bit-runs/theory10/"; N=56
pp={p["id"]:(p["q"],[g for g in p["alloc"]["ab"] if g not in p["q"].values()]) for p in json.load(open(P+"interact/panels.json"))["panels"]}; qs=json.load(open(P+"derive2/P/quads.json"))["quads"]; pp|={p["id"]:(p["q"],p["T"]) for p in qs}
def w(q):
    """group runs of 4 windows: node, transports of the 4 differences, states with gates off, two gain networks, pushes (counted 3 a group)"""
    prs=[tuple(sorted((q[x],q[y]))) for x,y in ("ab","ac","db","dc")]; k0=min(q.values()); S={j:max(k for i,k in prs if i==j) for j,_ in prs}
    return (N-k0)*1.1+2*1.1*sum(b-j for j,b in S.items())+sum(N-min(x) for x in {(k,) for _,k in prs}|set(prs))*1.1+2*4*(N-k0)+2*k0/4+3*1.1*sum(N-1-k for _,k in prs)
O=["q07s","q13s","q15s","q08s","q14s","q03s","q11s","q12s"]
print({i:round(w(pp[i][0])) for i in ("q15s","q11s","n00")}, "old", round(sum(w(pp[i][0]) for i in O)*16), "new", round(sum(w(pp[q["id"]][0]) for q in qs)*16), "nodes", 8*16, 24*16)
if len(sys.argv)>3:
    a,b,c=map(float,sys.argv[1:4]); x,y=w(pp["q15s"][0]),w(pp["q11s"][0]); r=(a-b)/(x-y); f=a-r*x; print(f"rate {r:.4f} s a group run, fixed {f:.1f} s a node; predicted n00 {f+r*w(pp['n00'][0]):.1f} measured {c}")
    for n,L in (("old",O),("new",[q["id"] for q in qs])): t=sum(f+r*w(pp[i][0]) for i in L)*16; print(n,round(t),"s")
