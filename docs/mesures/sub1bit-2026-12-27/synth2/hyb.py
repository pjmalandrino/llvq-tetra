"""gptqh8: attention = 3-bit rounding (bench2.rtn), MLP = T_gptqa8 files. usage: hyb.py q"""
from bench2 import *; from safetensors.torch import save_file; import shutil
o=SY/"w/T_gptqh8"; o.mkdir(exist_ok=True)
for k in range(1,N):
    if k%2: shutil.copy(SY/f"w/T_gptqa8/{k:02d}.safetensors",o/f"{k:02d}.safetensors")
    else: save_file({t:rtn(b.org.layers[k//2].get_submodule(ch.PATHS[t]).weight.data,8).cpu().contiguous() for t in "qkvo"},str(o/f"{k:02d}.safetensors"))
say("hybrid written")
