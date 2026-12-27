"""Single-group KL (validation bench, one coded group) of GPTQ against RTN at the same levels, blocks 3, 14, 26. usage: gate.py q net gptqN rtnB"""
import sys; from bench2 import *
setnet(sys.argv[2]); r={}
for kind in sys.argv[3:5]: setkind(kind); r[kind]=[b.single(k,1.) for l in (3,14,26) for k in (2*l,2*l+1)]; say("GATE singles",kind,"A3 M3 A14 M14 A26 M26",np.round(r[kind],5).tolist())
x,y=(np.array(r[k]) for k in sys.argv[3:5]); say("GATE",sys.argv[2:5],"lower on",int((x<y).sum()),"of 6; by block (attention + MLP)",(x.reshape(3,2).sum(1)<y.reshape(3,2).sum(1)).tolist())
