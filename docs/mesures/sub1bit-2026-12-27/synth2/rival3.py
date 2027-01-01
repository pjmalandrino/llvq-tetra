"""The cheap rival: the assembly itself on the 32 TRAIN windows of the bench, KL to the original, positions 1::4. Refuses to run before PREDICT-<net>-<kind>.md is frozen. Its number is then frozen in RIVAL-<net>-<kind>.md, before the validation pass. usage: rival.py q net kinds [posthoc]"""
import sys,hashlib,subprocess; from bench3 import *
net=sys.argv[2]; kinds=sys.argv[3].split(","); PH=len(sys.argv)>4
if not PH: [frozen(f"PREDICT-{net}-{k}.md") for k in kinds]
setnet(net); f=[]
def fins(M,coded):
    out=[]
    for i in range(0,len(X),8):
        h=b.org.embed_tokens(X[i:i+8]); h0=h
        for k in range(N):
            o0=h0+b.raw(b.org,k,h0); h=h+(cod(k)(h) if coded else b.raw(b.org,k,h)); h=h.clone(); h[:,0]=o0[:,0]; h0=o0
        out.append(b.fin(h))
    return torch.cat(out)
F0=fins(None,False)
for kind in kinds:
    setkind(kind); F1=fins(None,True); r=sum(float((lambda p,q:(p.exp()*(p-q)).sum())((F0[c]@b.E.T).log_softmax(-1),(F1[c]@b.E.T).log_softmax(-1))) for c in chunks(len(F0),128))/len(F0); np.save(SY/f"d/rival_{net}_{kind}.npy",r); say("RIVAL",net,kind,round(r,4),"post hoc" if PH else "")
    if not PH: fn=f"RIVAL-{net}-{kind}.md"; assert not (SY/f"d/true_{net}_{kind}.npz").exists(); (SY/fn).write_text(f"# {fn}: assembly on 32 train windows (measured): {r:.4f} nat. Frozen before the validation pass, {subprocess.getoutput('date')}\n"); open(SY/"PREDICT.sha256","a").write(hashlib.sha256((SY/fn).read_bytes()).hexdigest()+"  "+fn+"\n"); open(SY/"clock.txt","a").write(f"{subprocess.getoutput('date')} {fn} frozen\n")
