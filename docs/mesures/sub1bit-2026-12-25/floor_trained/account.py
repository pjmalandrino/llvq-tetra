"""account.py: the exact account of every arm at 1.0 b/w, S = 3, without a model."""
import sys, os
sys.dont_write_bytecode = True
sys.path.insert(0, "/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit")
import recipe_floor as f
r = f.recipe
own, _ = r.parse_own(["--model", "x", "--revision", "x", "--bpw", "1.0", "--product-word", "48"])
shapes = dict(q=(2048, 1024), k=(1024, 1024), v=(1024, 1024), o=(1024, 2048), gate=(3072, 1024), up=(3072, 1024), down=(1024, 3072))
weights = 28 * sum(n * m for n, m in shapes.values())
plain, size = r.make_account(shapes, 28, 3, own)
print("recipe.py itself, kept", size); r.print_account(plain, weights, print)
r.neuron_line = f.neuron_line
for arm in f.ARMS:
    acc, k = f.make_account(arm)(shapes, 28, 3, own)
    r.check_budget(acc, weights, own.bpw)
    print(f"\n{arm}: {f.CODER.name}, kept {k}, unused {int(weights * own.bpw) - r.total(acc.values())} bits"); r.print_account(acc, weights, print)
    if arm == "REF": assert acc == plain and k == size; print("REF equals recipe.py")
