"""128 documents of the C4 validation shard already on disk, at least 2,048 tokens each, first 2,048 tokens (calibration text for the gate's second reading)."""
import sys,gzip,json; sys.path[:0]=["/Users/pjmalandrino/llvq-sub1bit-runs/theory5"]; from lib import *; from gq import MOD; import transformers,glob
tok=transformers.AutoTokenizer.from_pretrained(MOD["i"][0],revision=MOD["i"][1]); o=[]; f=glob.glob(str(Path.home()/".cache/huggingface/hub/datasets--allenai--c4/snapshots/*/*/*.json.gz"))
f=f or glob.glob(str(Path.home()/".cache/huggingface/hub/datasets--allenai--c4/snapshots/**/*.json.gz"),recursive=True)
for n,l in enumerate(gzip.open(f[0],"rt")):
    t=json.loads(l)["text"]
    if len(t)<7000: continue
    i=tok(t,add_special_tokens=False)["input_ids"]
    if len(i)>=2048: o.append(i[:2048])
    if len(o)==128: break
torch.save(torch.tensor(o),"cache/c4_i.pt"); print(len(o),"documents out of the first",n+1)
