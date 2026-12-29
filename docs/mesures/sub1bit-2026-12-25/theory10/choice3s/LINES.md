# The decision pilot of choice2 (journal 317) on a second model, SmolLM2-360M. Frozen before any candidate is read

On the coordinator's order of 2026-12-29. 0 dollar, Mac GPU under `encoder-law/GPU-BUSY`, released between stages.
WikiText-2 train and validation only; the test split is never read.

## Question
On Qwen3-0.6B-Base, the clean map CM (it reads each coded group on the ORIGINAL stream only and never assembles the
compressed model) chose the k groups to restore as well as or better than the gradient at the assembled model G.
Does it on SmolLM2-360M?

## Object
- HuggingFaceTB/SmolLM2-360M (revision f8027fd0), 32 blocks, float32, MPS. ANCHOR: its .5 b/w container in every group
  but block 0's attention, which stays original (the bench's convention, as in choice2). 63 coded groups: 31 attention
  groups (blocks 1 to 31, low-rank products) and 32 MLP groups (576 neurons of 2,560 kept, kept units coded). Rebuilt
  here by a copy of `mask/build_sub1.py` (unchanged). NOT blind as a model: its joint KL on the bench's 32 validation
  windows is known, 3.212 nat. No restoration of it has been read by me.
- Bench convention as choice2: windows of 1,024, positions 1, 5, ... scored (256 a window), position 0 of the stream
  restored after every group.
- MOVES: 63 one-group restorations (attention included). A SET is k groups restored together, k = 1, 3, 6, 12, 31
  (31 = floor of half of 63, as 27 of 55).

## Lots (four, disjoint; chunk lists and hashes in `lots.json`, sealed with this file)
Train chunks (grid of 2,048, first 1,024 tokens) in the order of default_rng(11), AFTER removing the 32 chunks that
calibrated the container and the 2 chunks its builder set aside (default_rng(0), first 32 and last 2); choice2 did not
remove them. In that order: FIT = 0 to 15; PROPOSE = 96 to 127; VERIFY = 128 to 159. EVALUATE = validation chunks 32 to
63, read ONCE, after `DECISIONS.json` is hashed. Windows are chunks of the stream, not documents.

## Code check (after this seal, before any measured stage)
The anchor on validation chunks 0 to 31 against `mask/windows/run_s_n0.5.npz`: mean joint KL within 1 % of 3.21235, and
the weights' hash compared with the stored one (reported either way). Then choice2's checks on two FIT windows: slope of
four gates against a finite difference within 5 %, gates at 1 equal the restoration by weights within 2e-3 nat. A
failure stops the chain. The code is `choice3s.py`, made from choice2.py by `adapt.py`; its hash is recorded in
clock.txt when the check passes.

## Methods: those of choice2, code unchanged (its LINES-CHOICE2.md gives the definitions); budget 40 units a method
- CM, clean map: ridge maps fitted on FIT from both groups' outputs on the original stream; score = minus the slope of
  the estimated model's KL on PROPOSE. About 9 units.
- G, gradient at the anchor, slope alone: 6 units.
- PS, plain sum: the exact single KL of each group coded alone in the original: 32 units (28 for choice2's 55 groups).
- O2, second-order price at the original (half the sampled Fisher): 18 units; O2x with its cross terms.
- RANDOM: 8 random sets a size (seeds as choice2).
- Beside, no line on them: R (shrunk gradient, cross terms, verified on VERIFY), TC (type constants from blocks 3, 8,
  13, 18, 23, 28; 38 units), FL (stream target), DG (guided direct measures; 41 units, one over), Gc, GREEDY, DIAG.

## Order (each file hashed in clock.txt before the next step)
seal; code check; FIT; PROPOSE: `prices.npz` then `DECISIONS-A.json`; VERIFY: `DECISIONS.json`; EVALUATE once: the
anchor, all 63 single restorations, every method's set at every size, the 8 random sets a size.

## Statistic
PRIMARY: regret in KL on EVALUATE. At a size the best set is the one of lowest mean KL among all sets evaluated at that
size, random ones included; regret by window = KL_w(set) - KL_w(best set). Reported: window MEDIAN, with the mean and
the paired 95 % interval of the mean (t, 32 windows) beside. The comparison of two methods is the paired difference of
their regrets, which is the paired difference of their KLs. Beside, same positions: top-1 agreement with the original
and cross-entropy on the true next token. Harmful = a set whose mean KL is above the anchor's.

## Lines
- (a) CM's regret is not larger than G's by more than its paired interval at at least 4 sizes of 5: the interval of
  KL(CM) - KL(G) lies wholly above 0 at 1 size at most. KILL: wholly above 0 at 3 sizes or more. At exactly 2: fails,
  not killed. A yes to "as well as the gradient" is (a) holding, nothing less.
- (b) CM beats PS at sizes 1, 3, 6 and 12: the interval of KL(CM) - KL(PS) wholly below 0 at each of the four.
- (c) No CM set is harmful at any of the five sizes.
- (d) Spearman rank of CM's price (PROPOSE) with the 63 measured single benefits (EVALUATE) at least .7.
