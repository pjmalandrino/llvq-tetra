# Gains measured on each coded block alone, on the clean stream: do they give the loss of the joint network? (prepared 2026-12-31). NOT sealed, stages fit and run NOT launched

Labels: *measured* on the real model, *computed* on a toy or from arrays, *estimated* never run.

## 1. Object
As `../G/SPEC.md`, section 1: Qwen3-0.6B-Base, .5 b/w container `../N/w/q_n0.5`, 55 coded groups (1 to 55; even = attention, odd = MLP), group 0 never coded, first position restored after every group, 16 WikiText-2 TRAIN windows of `../N/lot.json`, 256 scored positions a window. Loss = mean KL(original || network), nat.

h*_k: clean stream at the input of group k. F_k: original group. Q_k: coded group. E_k = Q_k - F_k. h: the network's own stream.

## 2. The gains (stage `fit`, the 8 windows of `../G/fit_lot.json`)
Group k is evaluated alone. No jointly coded pass enters a block-local gain.

| set | definition | sees |
|---|---|---|
| SHR | s_k = <E_k(h*), F_k(h*)> / <F_k(h*), F_k(h*)> | the clean input only |
| ISO_0.25, ISO_0.5, ISO_1 | a_k = <dE, dF> / <dF, dF>, d Gaussian | clean input + d |
| NAT_0.25, NAT_0.5, NAT_1 | the same, d along (next fit window's clean stream at the same group and position) - h* | clean input + d |
| TRAJ (reference, NOT block-local) | `G_scalar` of `../G/fit.npz`, read, not refitted | the real damaged trajectory |

- dF = F_k(h* + d) - F_k(h*). dE = [Q_k(h* + d) - Q_k(h*)] - dF.
- Size: |d| = eps |h*| at every position. All positions but the first are moved at once.
- **First position.** As F and G handle it: it is restored, so it gets no probe and it is left out of every sum, SHR included.
- ISO: one draw a (window, group), seed 20261231 + 1000 w + k, on the CPU. The three sizes share the draw.
- NAT: "next" is cyclic, window 7 takes window 0.
- Sums over the 8 windows, positions 1 to 1,023 and channels, then one ratio.
- **Group 1.** It is measured like the others and stored (`measured`). It is never used: group 0 is never coded, so group 1 reads the clean stream in every network and its correction is 0. Its network gain is set to 0, as in G. 54 live gains.
- The first coded group of a set also reads the clean stream (group 2 in `attn`, group 28 in `late`), so its gain has no effect there.

`fit.npz`: network gains `a`, measured gains, the same a window, cos(dE, dF), R2 = cos^2 (in sample, not centred), the sums. **Reported only**: `damage`, the median over positions of |h_k - h*_k| / |h*_k| on the REAL trajectory of the fit windows. No gain reads it. The log prints none of this.

## 3. Sets of coded groups and networks (stage `run`)
| set c | coded groups | count |
|---|---|---|
| full | 1 to 55 | 55 |
| attn | even | 27 |
| mlp | odd | 28 |
| early | 1 to 27 | 27 |
| late | 28 to 55 | 28 |

Same partition as `../F/SPEC.md`. **There the other groups were REAL. Here they are ORIGINAL**: no error, no correction. No number of F for a half may be put beside these.

| network | recursion for k in the set |
|---|---|
| REAL_c | h + Q_k(h) |
| FS_c | h + F_k(h) + E_k(h*_k) |
| gain network | h + F_k(h) + E_k(h*_k) + a_k [F_k(h) - F_k(h*_k)] |

Ten networks a set: REAL_c, FS_c, TRAJ, SHR, six probes. 50 a window.
`derived.npz`: a window, set, network and position: KL(original || X), top-1 with the original, cross-entropy, KL(REAL_c || X), top-1 with REAL_c. Also 13 check columns and the sha256 of `fit.npz`, `../F/fixed.npz`, `../G/gain.npz`, `../G/fit.npz`. The log prints no loss.

## 4. Identities
1. On `full`, REAL and FS are those of `../F/fixed.npz` and TRAJ is `G_scalar` of `../G/gain.npz`, window by window. First act of each window; `run` stops and writes nothing at 1e-5 nat.
2. Gains 0 is FS_c. Exact dE is REAL_c. Checked on every window and set.
3. If Q_k = (1 + a_k) F_k + constant, every probe returns a_k and its network is REAL_c for every set.
4. **SHR returns a_k only if the constant is orthogonal to F_k(h*).** If not, it returns a_k + <constant, F> / <F, F>. SHR reads the error itself, a probe reads its change.

## 5. Stages and cost
| stage | content | seconds of lock |
|---|---|---|
| gate | 1 train window, and a second one for the NAT direction; identities only | 52, *measured* |
| fit | 8 fit windows | about 60, *estimated* (4.9 s a window, 16 s of loading) |
| run | 16 lot windows, 50 networks and 10 checks | about 210, *estimated* (11.5 s a window, 20 s of loading) |

## 6. Checks
1. *Toy, float64* (`toy_check.py`): the exact case, the case that breaks SHR alone, and coded groups with other weights.
2. *Tiny random Qwen3* (`dry_cpu.py`): gate, fit, run, reader. A gate that forgets one group of a set fails; a moved `gain.npz` stops the run.
3. *Gate, real weights*: `gate.pass`.
4. *Reader* (`read_derived.py synth`): twelve planted cases and eight edges.
