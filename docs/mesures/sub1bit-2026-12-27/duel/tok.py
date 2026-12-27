import sys
if __name__=="__main__":
    sys.path[:0]=["/Users/pjmalandrino/llvq-sub1bit-runs/theory5"]; from lib import *; from ids import ids_
    for w in "il":
        for s in ("train","validation"): print(w,s,len(ids_(w,s)))
