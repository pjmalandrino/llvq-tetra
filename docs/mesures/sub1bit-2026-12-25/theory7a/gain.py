"""gain.py w c : linear gain of the compressed against the original network for the same sources at amplitude 1/8, random signs (4 draws x +-), and per-source damage sum in each. Is the lower gain already there at small error?"""
import sys; src=open("resp.py").read().split("C=lambda")[0]; exec(src)
r=np.random.default_rng(9); D=[r.choice([-1.,1.],len(G)) for _ in range(4)]
for t in (.125,.5):
    o={}
    for eta in (0.,1.):
        x=[F(dict(zip(G,(s*t*d).tolist())),eta)/t/t for d in D for s in (1,-1)]; o[eta]=np.array(x); say(w,c,f"sources at t {t}, eta {eta}: F/t2 {np.mean(x):.4f} sd {np.std(x,ddof=1):.4f}")
    say("   gain ratio compressed/original",(o[1.]/o[0.]).mean())
