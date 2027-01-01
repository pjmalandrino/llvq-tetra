"""Singles only on the twin: S' by rate. usage: scan.py q R kinds"""
import sys; from bench3 import *
setnet(sys.argv[2])
rr=[(b.H[k+1]-b.H[k]).square().sum(-1).sqrt().median()/b.H[k].norm(dim=-1).median() for k in range(N)]; say("|g|/|h| by group, first 8 and last 4",[round(float(x),3) for x in rr[:8]+rr[-4:]])
for kind in sys.argv[3].split(","): setkind(kind); s=np.array([0.]+[b.single(k,1.) for k in range(1,N)]); say("SCAN",kind,"S'",round(s.sum(),4),"largest",round(s.max(),4),"group",int(s.argmax()),"median",round(float(np.median(s[1:])),5))
