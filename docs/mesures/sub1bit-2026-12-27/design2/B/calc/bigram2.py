exec(open("bigram.py").read().split("tot = ex.sum()")[0])
tot = ex.sum()
seen = np.zeros(len(inp), bool); k=0
for w in vid:
    s=set([int(w[0])])
    for j in range(1,len(w)):
        seen[k] = int(w[j]) in s; s.add(int(w[j])); k+=1
m = (nt < 0.1) & ~seen
print("near-certain new: input count quantiles", np.percentile(cin[m],[10,25,50,75,90]))
print("pb among them quantiles", np.percentile(pb[m],[10,25,50,75,90]))
piece = np.array([not tok.convert_ids_to_tokens(int(t)).startswith(("Ġ","Ċ")) for t in tgt])
print("share that are word-internal pieces", piece[m].mean())
idx = np.where(m)[0]; order = idx[np.argsort(-ex[idx])][:40]
flat = vid[:, :]
for i in order[:40]:
    w, p = divmod(i, 2047)
    ctx = tok.decode(vid[w, max(0,p-6):p+1]); print(repr(ctx), "->", repr(tok.decode([vid[w,p+1]])), f"ex {ex[i]:.2f} cin {cin[i]} pb {pb[i]:.2f}")
# share of total excess by input-count bins for rare inputs, any certainty
for lo,hi in ((0,5),(5,100),(100,10**9)):
    mm=(cin>=lo)&(cin<hi); print("input count",lo,hi,"tok",mm.mean(),"excess share",ex[mm].sum()/tot)
# excess where target is the second+ piece of a multi-token word (piece) AND input is a piece or word-start
print("word-internal targets: excess share", ex[piece].sum()/tot, " near-certain among them", (piece&(nt<0.1)).mean()/piece.mean())
