"""Perplexity of assembled arms, 32 validation windows of 1,024, every token, nothing restored, block 0's attention original. Run only after the joints of the arms concerned. usage: ppl.py model kinds"""
from laws import *; XV=torch.stack([x[:T] for x in blib.val(w,32)]).to(DEV)
def ppl(M):
    t=0.
    for i in range(0,len(XV),4):
        h=b.org.embed_tokens(XV[i:i+4])
        for k in range(N): h=h+b.raw(M,k,h)
        h=b.org.norm(h)[:,:-1]
        for j in range(len(h)): t-=float((h[j]@b.E.T).log_softmax(-1).gather(1,XV[i+j,1:,None].long()).cpu().double().sum())
    return float(np.exp(t/(len(XV)*(T-1))))
say(w,"original",round(ppl(b.org),3))
for kind in sys.argv[2].split(","): setarm(kind); say("PPL",w,kind,round(ppl(b.m),3))
