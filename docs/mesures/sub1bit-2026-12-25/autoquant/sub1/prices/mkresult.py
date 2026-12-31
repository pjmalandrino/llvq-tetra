import json; s=json.load(open("summary.json")); z=json.load(open("sensitivity.json")); f=lambda l:" ".join(map(str,l)); T=[]
for m in ("S1","S2","S3","X"):
    v=s[m]; T.append(f"### {m}: {v['groups_moved']} groups moved (q+k {v['moved_by_kind']['qk']}, v+o {v['moved_by_kind']['vo']}, MLP {v['moved_by_kind']['mlp']}), {v['bits']:,} bits, {v['unused_bits']:,} unused\nSummed price {v['predicted']:.4f} against {v['predicted_hand']:.4f} for HAND under {'S2' if m=='X' else 'its own'} price ({100*v['change']:+.1f} %).\n```\nq rank    {f(x[0] for x in v['qk'])}\nchannels  {f(v['vo'])}\nneurons   {f(v['mlp'])}\n```\n")
open("RESULT.md","w").write(f"""# Prices and allocations, seed 0 (2026-12-30)

Labels: *measured* unless said otherwise; allocations and summed prices are *computed*. Only WikiText-2 train was read. No arm was built.
Sources: `summary.json`, `sensitivity.json`, `solver_gates.json`, `s1.csv`, `s1.npz`, `R.npz`, `L.npz`, `windows.json`, `log*.txt`, `launcher*.log`, `tmp/cost*.json`.
Tables are in the builder's format, a list of 28 rows `{{"q","k","c","n"}}` (`build/recipe_alloc.py`, `read_table`), and pass its `--account-only`.

## Allocations (k rank follows q: 240/168, 336/240, 480/336)
{chr(10).join(T)}
Bits moved against HAND, in Mbit, by group of 7 blocks (0-6, 7-13, 14-20, 21-27): S1 {s['S1']['Mbit_against_hand_by_7_blocks']}, S2 {s['S2']['Mbit_against_hand_by_7_blocks']}, S3 {s['S3']['Mbit_against_hand_by_7_blocks']}, X {s['X']['Mbit_against_hand_by_7_blocks']}.
By kind (q+k, v+o, MLP): S1 -21.86, -4.48, +26.27; S2 -21.86, +16.43, +5.37; S3 -20.08, +5.97, +14.03.
Groups that differ: S1/S2 {s['diff']['S1/S2']}, S1/S3 {s['diff']['S1/S3']}, **S2/S3 {s['diff']['S2/S3']}**, S2/X {s['diff']['S2/X']}. S3 is therefore a separate arm.
X is the first draw of the permutation (seed 0). Its bits differ from S2's by 3,840, because v+o costs slightly more from block 3 on; it is under the cap.

## Prices
- HAND, KL to the original on the 16 price windows: 1.0287. Sums at the HAND level over 84 groups: S1 {s['sums']['S1']:.4f}, R {s['sums']['R']:.4f}, L {s['sums']['L']:.4f}.
- Rank correlations over 84 groups: R against S1 {s['rank']['R_vs_S1']}, L against R {s['rank']['L_vs_R']}, L against S1 {s['rank']['L_vs_S1']}. Much of this is the difference between kinds. Inside a kind (q+k, v+o, MLP): R against S1 {s['rank']['R_vs_S1 inside qk']}, {s['rank']['R_vs_S1 inside vo']}, {s['rank']['R_vs_S1 inside mlp']}; L against R {s['rank']['L_vs_R inside qk']}, {s['rank']['L_vs_R inside vo']}, {s['rank']['L_vs_R inside mlp']}.
- Floored at 1 % of the median: R 1 group (27 q+k), L 6 groups (q+k of blocks 4, 5, 7, 9, 10, 27).
- The state Lost Response predicts has a KL of 1.4097, against 1.0287 for HAND.
- S1 violations (KL not falling with the level): {len(s['violations'])} of 224 steps.
- MLP column against the old maps, 28 blocks, Spearman: {s['old_maps']['1128']['rho']} at 1,128 neurons, {s['old_maps']['2280']['rho']} at 2,280. Sums are {s['old_maps']['1128']['ratio_of_sums']:.2f} and {s['old_maps']['2280']['ratio_of_sums']:.2f} times the old ones (no stored first position there).

## R check on three groups (chosen before any reading): FAILS on one
| group | R | true fall when put back | ratio |
|---|---|---|---|
| block 5 q+k | +.00232 | -.00092 | -2.53 (sign differs) |
| block 12 v+o | .01229 | .00715 | 1.72 |
| block 20 MLP | .04363 | .02353 | 1.85 |

R is the correct slope: finite differences at 5 % agree within .2 % on four groups (`fdcheck.py`, 4 windows). The gap is curvature. Putting q+k back completely makes HAND slightly worse at block 5 (-.00195) and leaves it unchanged at block 9 (-.00006) on those windows. The likely reason is that `o` was refitted to the coded q and k; that reason was not tested. So S2 does not measure the finite effect of q+k.

## Stability (computed)
- Resampling the 16 windows 20 times changes this many groups (least, median, most): S1 {z['groups_changed_by_resampling_the_16_windows']['S1']}, S2 {z['groups_changed_by_resampling_the_16_windows']['S2']}, S3 {z['groups_changed_by_resampling_the_16_windows']['S3']}.
- The stored first position alone gives a KL of .001195, included in every S1 cell since the seal says "KL to the original". Subtracting it would change 0 groups in S1, 4 in S2, 12 in S3. The sealed definition was kept.

## Gates
- Block 0: q, k and v coded here equal HAND's reconstruction bit for bit. Same coder binary (sha 9cd44618).
- Bits billed by the coder equal `design/options.json` on all 308 cells.
- Equal prices give the all-HAND table, 427,198,208 bits. DP equals brute force on 200 toys of 6 groups. The pilot's solver gives the same three allocations.

## Cost
GPU lock held 6,477 s: R 97 s, S1 6,054 s, L 326 s. The S1 span also contains the 119 s of `fdcheck.py`.
| item | full-model forward passes of one 2,048 window | backward |
|---|---|---|
| S1 (all arms) | 5,892 | 3,584 one-block passes (128 full-model equivalents) |
| R (S2) | 104, checks included | 16 |
| L (S3) | 448, of which 384 to fit the maps | 16 |

Counted as attention plus MLP calls over 56; output-head readings are not counted. S2 also needs an assembled HAND (2,631 s, `hand/launcher.log`).

## Readings of the seal, and departures
1. MLP cells code the closed-form `down` once at full strength. The recipe's dose (choice among 0, 1/2, 1) is not applied.
2. q+k cells: `o` is solved again in closed form but stays uncoded. In v+o cells q and k are the original's.
3. S1 took 101 min, not 40. From 19:47 it ran as four processes (`s1b.py` is `s1.py` with other scratch names). The matquant coder stayed at one call of 4 threads at a time; other CPU algebra could overlap beyond 4 threads.
4. L uses the codes of the S1 cells at the HAND level, not HAND's own. The two attention groups are contrasts against the joint coded attention, as for R.
5. The fitted maps (`tmp/maps.pt`) were deleted after use; `rl.py L` rebuilds them.

## Not checked
Seed 1. The true fall of the other 81 groups. The effect of readings 1 and 2 on the allocations. Whether any allocation lowers the KL: additive prices moving 65 to 73 groups at once are an extrapolation.
""")
