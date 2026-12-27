exec(open("bigram.py").read().split("tot = ex.sum()")[0])
tot = ex.sum()
piece = np.array([not tok.convert_ids_to_tokens(int(t)).startswith(("Ġ","Ċ")) for t in tgt])
inpiece = np.array([not tok.convert_ids_to_tokens(int(t)).startswith(("Ġ","Ċ")) for t in inp])
for name, m in [("piece&nt<0.1", piece&(nt<0.1)), ("piece&nt<0.5", piece&(nt<0.5)), ("nt<0.5", nt<0.5),
                ("excess>5", ex>5), ("excess>3", ex>3), ("excess>1", ex>1), ("excess<0", ex<0)]:
    print(f"{name:14s} tok {m.mean():.3f} excess share {ex[m].sum()/tot:+.3f} mean ex {ex[m].mean():.2f}")
# loss concentrated: Lorenz
s = np.sort(ex)[::-1]; c = np.cumsum(s)/tot
for q in (0.01,0.05,0.1,0.2,0.3):
    print("top", q, "of positions hold", round(c[int(q*len(s))],3), "of excess")
