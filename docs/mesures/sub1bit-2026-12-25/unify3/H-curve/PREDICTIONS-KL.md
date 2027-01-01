# H-curve: the numbers of P3, by the procedure frozen in PREDICTIONS.md (sha256 7bc48167...), written BEFORE any joint KL was opened

Pass: `hc.py run`, the original Qwen3-0.6B-Base, 8 validation windows of 512, CPU, 333 s, output `hc_q.npz`. No coded weight read.
Not opened when this file was hashed: `theory10/mask/RESULTS.md` (the coordinator's message about it arrived after the pass; I had read from that
message only: MA misses the joint by 26.8 % on average, error rising with the rate to +41 and +47 %; V1 3.3 %; 1.135 x plain sum 4.6 %; no joint in nat),
`theory10/ladder/table.csv`, journal 226 to 239 and 253 onward, any windows file.

| b/w | S(b), plain sum read on the original, nat | KL_B = 1.135 S (PRIMARY) | KL_B(b)/KL_B(1.0) | KL_A (first-order thinned network) | KL_A(b)/KL_A(1.0) |
|---|---|---|---|---|---|
| 0.5 | 2.4099 | 2.7352 | 2.439 | 2.5234 | 1.424 |
| 0.6 | 2.0430 | 2.3188 | 2.067 | 2.1135 | 1.193 |
| 0.75 | 1.5464 | 1.7552 | 1.565 | 1.8787 | 1.060 |
| 0.9 | 1.1762 | 1.3350 | 1.190 | 1.7235 | 0.973 |
| 1.0 | 0.9882 | 1.1216 | 1.000 | 1.7722 | 1.000 |

The two sign draws of S: 2.321/2.499, 1.939/2.147, 1.485/1.608, 1.107/1.245, 0.928/1.049.
Seen in the pass's log before hashing, and my reading of it, said before the truth is opened: the attention twin is far cruder than I wrote in
PREDICTIONS.md. Its clean error is .43 to .84 of the attention's output energy in blocks 10 to 20 at .5 b/w and ABOVE 1 in blocks 21 to 25 (1.7, 1.4,
2.3, 1.3, 1.5): a rank cut with no refit of o and no derived metric. I therefore expect the LEVEL line to fail high, by a factor I cannot bound, and
the SHAPE to be too steep (the twin's error falls by 2.8 from .5 to 1.0 b/w where the MLP's falls by about 2). The lines stay as frozen. The first-order
gap of the thinned network reaches a relative energy of .5 to 1.2 in mid depth: predictor A is outside the range of a first-order statement.
Lines (unchanged): SHAPE: each of the four ratios of column 4 within 15 % of the measured ratio, kill if one is off by more than 25 % or the mean
absolute error is above 15 %. LEVEL: mean absolute error of column 3 at most 30 %, kill above 50 %.
