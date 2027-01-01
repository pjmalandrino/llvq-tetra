import os,sys,time
os.environ["HF_HUB_OFFLINE"]="1"; os.environ["OMP_NUM_THREADS"]="2"
sys.path.insert(0,"/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit"); sys.dont_write_bytecode=True
import carto as ct, torch, json
torch.set_num_threads(2)
sb=ct.sb
conf=json.load(open("/Users/pjmalandrino/llvq-sub1bit-runs/carto/Qwen3-0.6B-Base@da87bfb6/run.json")); print(conf)
m=sb.ch.load_model(conf["model"],conf["revision"])
for p in m.parameters(): p.requires_grad_(False)
T=2048; pe=m.rotary_emb(torch.zeros(1,1,1024),torch.arange(T)[None])
cal=sb.grid(sb.split_ids(conf["model"],conf["revision"],"train",ct.RUNS/"cache"),T)
import numpy as np
order=np.random.default_rng(0).permutation(len(cal)); print(len(cal))
h=m.embed_tokens(torch.from_numpy(cal[order[0]])[None])
with torch.no_grad():
  t=time.time()
  for L in range(4): h=m.layers[L](h,attention_mask=None,position_embeddings=pe)
  print("4 blocks",time.time()-t)
  t=time.time(); lt=torch.log_softmax(m.norm(h)[0][:512]@m.embed_tokens.weight.T,-1); print("head 512",time.time()-t)
