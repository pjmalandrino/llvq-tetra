import sys; sys.path.insert(0,"/Users/pjmalandrino/llvq-sub1bit-runs/theory5")
from lib import *
if __name__=="__main__": print(len(sb.split_ids(*MODELS["l"],"validation",Path(__file__).parent/"cache")))
