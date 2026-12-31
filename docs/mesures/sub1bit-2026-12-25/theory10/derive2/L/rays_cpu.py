"""CPU, 2 threads, ONE FIT train window: points used by the solo paths and their closure on the true loss, with level.py's own settings. Terms are not printed"""
import os, sys; os.environ["DEV"] = "cpu"; sys.dont_write_bytecode = True
from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); sys.argv = ["level.py", "x"]
import level; from level import *
load_anchor("A"); c, net = batch(windows("FIT", 4)[:1]); say("RTOL", RTOL, "RMAX", RMAX)
for i in (1, 2, 3, 5, 8, 11, 15, 28, 53, 55): L_ = float(np_(path_loss(net, advance(net, i, c["H"][i], 1.), OFF, i + 1))[0]); R = ray(net, c, i); say(f"group {i}: points {R['n']}, estimate {R['err']:.1e}, |closure| {abs(R['I'].sum() - L_):.1e} nat")
