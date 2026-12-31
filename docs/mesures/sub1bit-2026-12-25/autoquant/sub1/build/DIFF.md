# recipe_alloc.py against recipe_ch.py: every changed line

recipe_ch.py sha256 5aefbcfb5425bdfb9cd87957ac40532e0ec5d84c623bde8a3771067cb2fd7714; recipe_alloc.py sha256 483f7102fa66de12a5ba2bce58b72e59b6da524ff68b2d2cda07fd95f687b769. The other modules are imported from the worktree, unmodified.

```diff
--- /Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit/recipe_ch.py	2026-12-25 11:40:00
+++ /Users/pjmalandrino/llvq-sub1bit-runs/autoquant/sub1/build/recipe_alloc.py	2026-12-30 18:56:12
@@ -12,8 +12,15 @@
   4. the MLP takes all that is left, as in recipe.py.
 S, the block from which the first position is stored, is found as in recipe.py, v being coded in channels there too.
 Next command: the global stage, unchanged (sink_global.py, or global_tune.py after --no-sink).
+
+COPY of recipe_ch.py (AutoQuant under 1 bit, PREREG-SUB1). Added: --alloc table.json, --account-only. DIFF.md lists the lines.
+  --alloc FILE     28 rows {"q": rank, "k": rank, "c": value channels, "n": neurons}, or {"qk": [q, k], "vo": c, "mlp": n}.
+                   The table replaces steps 1, 2 and 4 above; S is frozen at 3; a total above 427,198,208 bits is refused.
+  --account-only   print the account from the model's config and stop: no weights, no GPU. S = 3 is taken as given.
 """
 import argparse
+import hashlib
+import json
 import math
 import os
 import sys
@@ -23,19 +30,25 @@
 def parse_switch(argv):
     p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
     p.add_argument("--channels", action="store_true")
+    p.add_argument("--alloc", type=Path)
+    p.add_argument("--account-only", action="store_true")
     own, rest = p.parse_known_args(argv)
-    return own.channels, rest
+    if (own.alloc or own.account_only) and not own.channels:
+        p.error("--alloc and --account-only want --channels")
+    return own.channels, own.alloc, own.account_only, rest
 
 
 if __name__ == "__main__":
-    CHANNELS, REST = parse_switch(sys.argv[1:])
+    CHANNELS, ALLOC, ACCOUNT_ONLY, REST = parse_switch(sys.argv[1:])
     os.environ["HF_HUB_OFFLINE"] = "1"
     _p = argparse.ArgumentParser(add_help=False)      # as recipe.py: thread counts come before numpy and torch
     _p.add_argument("--threads", type=int, default=4)
     for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
         os.environ[_v] = str(_p.parse_known_args(REST)[0].threads)
 
-sys.path.insert(0, str(Path(__file__).resolve().parent))
+SOURCE = Path("/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/sub1bit/ops/sub1bit")
+sys.dont_write_bytecode = True
+sys.path.insert(0, str(SOURCE))
 import recipe  # noqa: E402  (first: it imports sandbox.py, which must come before numpy)
 import torch  # noqa: E402
 import channels as vc  # noqa: E402
@@ -80,17 +93,119 @@
     return account, size
 
 
+# ---------------------------------------------------------------- the allocation table
+
+CAP, START = 427_198_208, 3         # the bits HAND bills; the block from which the first position is stored, frozen
+
+
+def read_table(path, shapes, blocks):
+    """The rows of the table, checked against what the containers can code."""
+    raw = json.loads(Path(path).read_text())
+    rows = [dict(zip("qkcn", (*r["qk"], r["vo"], r["mlp"]))) if "qk" in r else dict(r) for r in raw]
+    (channels, hidden), width = shapes["v"], shapes["up"][0]
+    if len(rows) != blocks:
+        raise SystemExit(f"{path}: {len(rows)} rows for {blocks} blocks")
+    for L, r in enumerate(rows):
+        good = set(r) == set("qkcn") and all(type(x) is int for x in r.values()) \
+            and all(0 < r[t] < hidden and r[t] % recipe.GROUP == 0 for t in PRODUCTS) \
+            and 0 < r["c"] <= channels and r["c"] % (recipe.GROUP // 2) == 0 and 0 < r["n"] <= width
+        if not good:
+            raise SystemExit(f"{path}, block {L}: {r} is not a row the recipe can code")
+    return rows
+
+
+def table_account(shapes, table, start, own):
+    """make_account with the sizes of each block read from its row. The lines are recipe.py's and channels.py's own."""
+    (channels, hidden), width, blocks = shapes["v"], shapes["up"][0], len(table)
+    account = {}
+    for L, r in enumerate(table):
+        lines = {t: recipe.matrix_line(t, *shapes[t], r[t], own.product_word) for t in PRODUCTS}
+        lines |= vc.lines(r["c"], channels, hidden, shapes["o"][1] // channels)
+        lines |= {t: recipe.neuron_line(t, *shapes[t], r["n"], math.ceil(math.log2(width))) for t in recipe.MLP}
+        lines["first"] = recipe.first_position_line(L, start, blocks, hidden, channels)
+        if L >= start:
+            lines["first"]["first position"] -= recipe.F16 * (channels - r["c"])
+        account |= {(L, t): line for t, line in lines.items()}
+    return account
+
+
+def print_table(table, path, log):
+    log(f"allocation {path}, sha256 {hashlib.sha256(Path(path).read_bytes()).hexdigest()}")
+    for L, r in enumerate(table):
+        log(f"    block {L:2d}: ranks q {r['q']}, k {r['k']}; {r['c']} value channels; {r['n']} neurons")
+
+
+def check_cap(account, log):
+    got = recipe.total(account.values())
+    if got > CAP:
+        raise SystemExit(f"the table is over the cap: {got} bits for {CAP}, {got - CAP} too many")
+    log(f"cap {CAP} bits, unused {CAP - got}")
+
+
+def account_only(own):
+    """The account without the model: the shapes come from its config."""
+    from transformers import AutoConfig
+    c = AutoConfig.from_pretrained(own.model, revision=own.revision)
+    h, w, q, k = c.hidden_size, c.intermediate_size, c.num_attention_heads * c.head_dim, c.num_key_value_heads * c.head_dim
+    shapes = {"q": (q, h), "k": (k, h), "v": (k, h), "o": (h, q), "gate": (w, h), "up": (w, h), "down": (h, w)}
+    blocks = c.num_hidden_layers
+    weights = blocks * sum(n * m for n, m in shapes.values())
+    if ALLOC:
+        table = read_table(ALLOC, shapes, blocks)
+        account = table_account(shapes, table, START, own)
+        print_table(table, ALLOC, print)
+    else:
+        account, size = make_account(shapes, blocks, START, own)
+        print(f"each MLP: {size} neurons of {shapes['up'][0]} kept")
+        ranks, count = sizes(shapes, own)
+        print(f"each attention: {count} value channels of {shapes['v'][0]} kept; ranks "
+              + ", ".join(f"{t} {r or 'dense'}" for t, r in ranks.items()) + f", products in {own.product_word}-bit words")
+    recipe.print_account(account, weights, print)
+    if ALLOC:
+        check_cap(account, print)
+    else:
+        recipe.check_budget(account, weights, own.bpw)
+
+
 # ---------------------------------------------------------------- the block stage
 
 class ChannelRecipe(recipe.Recipe):
     """recipe.Recipe where it reads the account or the code of v; the rest is inherited."""
 
+    table = None                    # the rows of --alloc, or None: recipe_ch.py as it was
+
     def __init__(self, *args, **kw):
         super().__init__(*args, **kw)
         self.container.count = sizes(self.shapes, self.own)[1]
+        if ALLOC:
+            self.table = read_table(ALLOC, self.shapes, len(self.model.layers))
+            recipe.check_budget(table_account(self.shapes, self.table, START, self.own), 1, CAP)      # refused before any GPU work
 
+    def _take(self, L):
+        """The sizes of block L, put where the containers read them."""
+        row = self.table[L]
+        for f in self.fn.values():
+            if isinstance(f, recipe.Products):
+                f.ranks = {t: row[t] for t in PRODUCTS}
+            elif isinstance(f, recipe.WholeNeurons):
+                f.kept, f.index_bits = row["n"], math.ceil(math.log2(self.shapes["up"][0]))
+        self.container.count = row["c"]
+
+    def _settle_table(self):
+        self.weights = len(self.table) * sum(n * m for n, m in self.shapes.values())
+        if self.start_block != START:
+            raise SystemExit(f"--alloc wants the first position stored from block {START}, not {self.start_block}")
+        self.account = table_account(self.shapes, self.table, START, self.own)
+        print_table(self.table, ALLOC, self.log)
+        recipe.print_account(self.account, self.weights, self.log)
+        check_cap(self.account, self.log)
+        if self.own.plan_only:
+            raise SystemExit(0)
+
     def _settle(self):
         """Everything the budget decides, once S is known."""
+        if self.table:
+            return self._settle_table()
         shapes, blocks, own = self.shapes, len(self.model.layers), self.own
         self.weights = blocks * sum(n * m for n, m in shapes.values())
         start = blocks + 1 if self.start_block is None else self.start_block
@@ -114,6 +229,8 @@
         """recipe.Recipe.step_train, except that the stored value vector is billed for its kept channels only."""
         if self.account is None:
             self._settle()
+        if self.table:
+            self._take(self.L)
         L, before = self.L, len(self.rows)
         drift = super(recipe.Recipe, self).step_train()
         stored = getattr(self.model.layers[L], "sink", None)
@@ -130,6 +247,11 @@
     def rule(self, ids):
         """S, by recipe.py's rule. That rule codes q, k, v of the original blocks through `ml.MetricLSBox._compress`, restores o
         and expects v in its original basis. The cut also turns v in place: here v is restored too, and its code turned back."""
+        if self.table:              # frozen: the search codes with the budget's uniform sizes, which the table replaces
+            for p in self.model.parameters():
+                p.requires_grad_(False)     # the one thing the search leaves behind
+            self.log(f"S = {START}")
+            return START
         plain = ml.MetricLSBox
 
         class TurnedBack:
@@ -162,6 +284,9 @@
 
 if __name__ == "__main__":
     OWN, REST = recipe.parse_own(REST)
+    if ACCOUNT_ONLY:
+        account_only(OWN)
+        raise SystemExit(0)
     if CHANNELS:
         use_channels(OWN)
     recipe.main(OWN, REST)
```
