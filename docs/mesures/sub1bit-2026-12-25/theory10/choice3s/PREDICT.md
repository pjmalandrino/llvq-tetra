# Forecasts, written with LINES.md before any candidate is read

What I know: choice2's results on Qwen3-0.6B (CM separated better than G at 1, 6, 12, 27, tied at 3; ranks CM .80,
G .94, PS .19); SmolLM2's joint KL at this container (3.212 nat, more damaged than Qwen's 2.402); the clean-stream law
V1 lands 4 % high on this joint.

| line | my odds that it HOLDS | reason |
|---|---|---|
| (a) CM not worse than G at 4 sizes of 5 | .60 | the second model usually brings part of a surprise back; KILL .20 |
| (b) CM beats PS at 1, 3, 6, 12, all separated | .70 | PS was at chance once; one unlucky size is enough to fail |
| (c) no harmful CM set | .93 | |
| (d) CM's rank at least .7 | .60 | .80 on Qwen; a more damaged anchor is harder for a linear map |

Beside: CM separated BETTER than G at 3 sizes or more: .35. G's rank at least .85: .75. PS's rank under .5: .75.
PS catches G (not separated) at 31: .50. Anchor's KL on EVALUATE in [2.8, 3.6]: .85.

If (a) is killed: the Qwen result was one model's; "choose without assembling" leaves the claims. If (a) holds: two
models, one kind of container, still no derivation of why.
