# Where the 6,054 s of the S1 price pass went (2026-12-30)

Sources: `prices/log_*.txt`, `logB_*.txt`, `box_*.log`, `boxB_*.log`, file dates of `prices/blocks/`. Read by `split_logs.py`, output
`split_logs.txt`. Everything in the first two tables is *measured*, waits included; the third is *estimated* (`estimate.py`).

## 1. The coder lock (*measured*, rebuilt from the end and the length of each of the 616 calls)
One call at a time over four processes, 4 threads.
| period | length | lock held |
|---|---|---|
| two processes (19:35 to 19:47) | 753 s | 62 % |
| four processes (19:47 to 21:00) | 4,347 s | 94 % |
| attention alone at the end | 361 s | 28 % |
| whole span | 6,050 s | 82 % (4,952 s at most) |

By matrix: gate+up 1,972 s, down 1,141, o 710, q 502, v 373, k 253. The MLP takes 63 %. Waits for the lock add up to 6,976 s over the processes.
Held time is an upper bound: a process that asks while another holds the lock is counted from the release, and the hold includes its numpy preparation.

## 2. One attention block alone on the machine (*measured*, blocks 14 and 15, 155 and 157 s)
| phase | s | once a block or a level |
|---|---|---|
| coder, q k v o at 4 threads | 50 | level |
| metric of q, k, v: the 128 one-block backward passes | 25 | block |
| closed form of o, 7 times | 26 | level |
| tail to the end of the network, 7 cells of 16 windows | 31 | level |
| KL reading, 7 cells and the original | 22 | level |
| Hessian of o's input, 4 times | 6 | level |
| original outputs, mid state, first Hessian | 4 | block |

The KL reading was not counted in `RESULT.md`. One reading is a product by a 151,936 x 1,024 head on 2,047 positions, about 6 blocks' worth of work.
No MLP block ran alone: its quiet clocks are not known. With two processes: down's closed form 8 to 13 s a level, tails 8 to 12 s, first gap 7 to 12 s.

## 3. Two busy resources (*estimated*)
| | coder (CPU) | GPU |
|---|---|---|
| quiet work of the whole pass | 3,900 s | 4,000 s |

The coder figure scales the quiet attention clock (4.33 s a million weights) to the MLP. The GPU figure rests on an assumed split of the
torch phases between GPU and CPU algebra. In that figure tails and KL readings are about 60 %. So the pass was not bound by the
coder alone: a coder twice as fast leaves the GPU, and the reverse.

## 4. Not attributable
- GPU against CPU inside the metric and the closed forms (no stored clock separates them).
- How much each process slowed the others. The mean closed form of o took 1.4 times its quiet length, the metric 1.4 to 1.6, the last gap (tail and reading) 1.7 (first shard).
- The MLP's own quiet time.
- `fdcheck.py` (119 s, `RESULT.md`): outside the four logs, and it ran on the same GPU.
