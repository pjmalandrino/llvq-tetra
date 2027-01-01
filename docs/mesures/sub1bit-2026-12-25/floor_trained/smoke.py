"""S=<S> smoke.py <args of recipe_floor.py>, or of recipe.py when --mlp-arm is absent: S given, to skip the 28 blocks of step 1. Gates only."""
import os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit")
argv = sys.argv[1:]
if "--mlp-arm" in argv:
    import recipe_floor as f
    arm, argv = f.parse_arm(argv); recipe = f.recipe
else:
    import recipe
own, rest = recipe.parse_own(argv)
if "f" in globals(): f.use_arm(arm, own)
recipe.Recipe.start_block = int(os.environ["S"]); recipe.main(own, rest)
