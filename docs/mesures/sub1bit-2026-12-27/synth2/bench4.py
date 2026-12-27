"""bench3 with the fix: a 1-bit kind reloads its own attention (products) before anything is read."""
from bench3 import *
_setkind=setkind
def setkind(kind):
    if b.net=="T" and kind in KD: b.load(b.AT,"x")
    return _setkind(kind)
