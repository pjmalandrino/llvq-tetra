"""Singles only, no assembled pass. usage: levels.py model kinds [NW by env]. Saves windows/singles_<model>_<kind>.npz"""
from laws import *
for kind in sys.argv[2].split(","):
    setarm(kind); s=singles(); np.savez(SY/f"windows/singles_{w}_{kind}_{NW}.npz",s=s); m=s.mean(1); say(w,kind,NW,"windows: S'",round(m.sum(),4),"attention",round(m[::2].sum(),4),"MLP",round(m[1::2].sum(),4),"largest",round(m.max(),4),"group",int(m.argmax()))
