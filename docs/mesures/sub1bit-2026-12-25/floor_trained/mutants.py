"""mutants.py <arm> <run>: the true account passes, and every line of it set to 0, or changed by one bit, is refused."""
import copy, json, os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ[v] = "4"
sys.dont_write_bytecode = True
sys.path.insert(0, "/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit")
import recipe_floor as f
r, arm = f.recipe, sys.argv[1]
res = json.load(open(sys.argv[2] + "/result.json")); rows = res["matrices_detail"]
own, _ = r.parse_own(["--model", "x", "--revision", "x", "--bpw", "1.0", "--product-word", "48"]); f.use_arm(arm, own)
shapes = {x["type"]: (x["n"], x["m"]) for x in rows if x["type"] != "first"}
weights = 28 * sum(n * m for n, m in shapes.values())
acc, size = r.make_account(shapes, 28, int(sys.argv[3]), own)
def refused(g, *a):
    try: g(*a)
    except SystemExit as e: return str(e)
r.check_budget(acc, weights, 1.0); r.check_coded(acc, rows)
got = sum(x["bits"]["total"] for x in rows); want = r.total(l for (b, _), l in acc.items() if b < 3)
assert got == want
done = caught = 0
for x in rows:
    for c, bits in acc[x["block"], x["type"]].items():
        for new in {0, bits + 1, bits - 1} - {bits, -1}:
            bad = copy.deepcopy(acc); bad[x["block"], x["type"]][c] = new; done += 1; caught += bool(refused(r.check_coded, bad, rows))
bad = copy.deepcopy(acc); bad[27, "down"]["codes"] += weights - r.total(acc.values()) + 1
more = 28 * r.total([f.neuron_line(t, *shapes[t], size + 1, 12) for t in r.MLP]) + r.total(l for (b, t), l in acc.items() if t not in r.MLP)
print(f"{arm}: {f.CODER.name}, kept {size}, {r.total(acc.values())} bits, {r.total(acc.values()) / weights:.6f} b/w; 3 coded blocks cost {got} = the account; "
      f"mutants refused {caught} of {done}; one bit over the budget: {'refused' if refused(r.check_budget, bad, weights, 1.0) else 'ACCEPTED'}; "
      f"one more neuron a block: {'over' if more > weights else 'fits'}")
