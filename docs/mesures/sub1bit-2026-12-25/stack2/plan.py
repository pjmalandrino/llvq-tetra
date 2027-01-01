import sys,os
sys.dont_write_bytecode=True; sys.path.insert(0,"/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit")
import recipe_floor as rf; rc=rf.recipe
sh={'q':(2048,1024),'k':(1024,1024),'v':(1024,1024),'o':(1024,2048),'gate':(3072,1024),'up':(3072,1024),'down':(1024,3072)}
N=28*sum(a*b for a,b in sh.values())
orig=rc._base=rc.make_account
def go(b,arm=None,r=None):
    own,_=rc.parse_own(["--model","x","--revision","y","--bpw",str(b),"--product-word","48"])
    save=rc.attention_ranks,rc.neuron_line,rc.make_account
    if r: rc.attention_ranks=lambda *_:dict(zip("qkvo",r))
    if arm: rc.neuron_line,rc.make_account=rf.neuron_line,rf.make_account(arm)
    acc,size=rc.make_account(sh,28,3,own); ranks=rc.attention_ranks(sh,own)
    att=sum(rc.total([l]) for (L,t),l in acc.items() if t in "qkvo" )
    print(b,arm,ranks,"neurons",size,"total %.6f att %.6f mlp"%(rc.total(acc.values())/N,att/N)); rc.attention_ranks,rc.neuron_line,rc.make_account=save
for b in (.5,1.0): go(b); go(b,"MID")
for r in ((360,288,288,360),(384,312,312,384),(408,312,312,408),(432,336,336,432),(432,360,360,432)): go(1.0,None,r)
for r in ((192,144,144,192),(216,168,168,216)): go(.5,None,r); go(.5,"MID",r)
