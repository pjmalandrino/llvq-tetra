"""bench2 plus finer grids (Gaussian-optimal uniform steps for 32, 64, 128, 256, 512, 1024 levels; the row search .4 to 3 is unchanged)."""
from bench2 import *; import bench2 as b2_
b2_.STEP.update({32:.1881,64:.1041,128:.0569,256:.0308,512:.0166,1024:.0089}); b2_.LEV.update(rtn5=32,rtn6=64,rtn7=128,rtn8=256,rtn9=512,rtnA=1024)
def _init(m,seed=7):
    """twin G: every matrix and the token table Gaussian at the config's initializer_range (.02), every norm vector 1: the network at random initialisation (same recipe as randvs/twin.py 'G')"""
    cpu=torch.Generator().manual_seed(seed); done=set()
    for nm,p in m.named_parameters():
        if id(p) in done: continue
        done.add(id(p)); p.data=(torch.ones(p.shape) if p.dim()==1 else torch.randn(p.shape,generator=cpu)*.02).to(p.device)
    return m
_setnet=b2_.setnet
def setnet(net):
    if net=="G": b2_.randomise=_init; _setnet("R"); b.net="G"
    else: _setnet(net)
