# Dossier of facts for the unification study (main session, 2026-12-28 evening)

Everything a theorist needs to start, with its status. Labels: IDENTITY (exact), PUBLISHED (others'), MEASURED
(ours, with the journal point), FELL (tested and refuted here), OPEN. The journal is
`/Users/pjmalandrino/llvq-sub1bit-runs/FINDINGS.md` (points numbered; 171 to 237 are the relevant ones).

## 0. The operator's top-down statement (his words, then the second reader's architecture)
"Our law should look, a little naively, like f(targets[], existing model, KL, top-1) = optimum", and "our
propagation law is an input" of that function. Proposed architecture, four levels, links to be shown, not assumed:
1. Optimisation: Q* = argmin over admissible transformations Q at budget B of a functional cost L(M, Q).
2. Propagation: d_(k+1) ~ d_k + (I - P_k) R_k(d_k) + e_k, with d_k the inherited perturbation, R_k the natural
   response of block k, P_k an operator of lost response, e_k the local perturbation.
3. Degradation of the outputs: z~ = alpha z + b + eps (amplitude kept, offset, residual noise).
4. Decision: predicted KL and predicted top-1 agreement as functions of (alpha, b, covariance of eps) and of the
   original model's margins.
His question on top: are the lost response, the memory and the fresh energy three properties of ONE operator?

## 1. Objects and notation used so far
h_k: clean residual stream entering group k (a group is the attention or the MLP of one block). d_k: gap between
the compressed and the clean stream. F_k: a group; Fhat_k its compressed version. g_k = F_k(h_k).
G_k(d) = F_k(h_k + d) - F_k(h_k): the ORIGINAL group's response to an inherited gap (R_k above).
E_k(x) = Fhat_k(x) - F_k(x): the group's error field. e_k = E_k(h_k): its error on the clean stream.
I_k = E_k(h_k + d_k) - E_k(h_k): the interaction.
IDENTITY (PUBLISHED: arXiv 2607.14630 lemma 1; 2608.08188 eq. 11): d_(k+1) = d_k + G_k(d_k) + E_k(h_k) + I_k.
Applied exactly it IS the forward pass of the assembled model (2607.14630, corollary 1).
Our model of I (law v4, `v4/V4.md`): with E_k(h_k) = -Q_k g_k + b_k |h_k| + eps_k (least squares),
  I_k = -Q'_k G_k(d_k) + (c_k - 1) eps_k + sqrt(r2_k - c_k^2) |eps_k| z_k,
Q'_k a ridge map (a MATRIX, not a scalar) from G to the change of the error; c_k = <eps, eps'>/|eps|^2 the memory,
r2_k = |eps'|^2/|eps|^2 the energy, eps' the residual on the displaced stream, z a unit draw with the residual's
covariance shape. V4.md already calls Q' "the mean of the error field along G", c the off-diagonal and r2 the
diagonal of its two-point function. Two-term reading (points 203 to 206): r2(s) - 1 = L s + Q s^2 along a
displacement of size s; crossover a_c = -L/Q.

## 2. MEASURED, with what it supports
- Law v4 (three probe passes a group, at a displacement computed by the recursion): 5.3 % mean absolute error on
  the joint KL of 25 known arms, three families (plain sum 17.0, K0 = interaction dropped 26.6) (175); blind,
  six arms, 4.1 % (213); blind, four containers at .6 and .9 b/w, 3.7 % (232); the sealed Qwen3-4B (Tetra + int4),
  +14.3 % for +62 % by the plain sum, mean 12.2 % on seven allocations, too high on all seven (222).
- By regime, 31 arms (226): 4 bits and more: K0 3.9 %, with the response 1.9, full 1.4. 3 bits: 22.7, 11.5, 8.4.
  Under 1 bit (containers that remove whole MLP neurons): 185 %, 3.1, 3.6.
- The lost response alone (law F: one probe pass) does as well as the full law under 1 bit, blind (232), and
  predicts amplitude kept, noise, KL and top-1 change on eight arms: .006, 3.3 %, 5.2 %, 1.4 point, against
  .078, 24 %, 55 %, 7.1 points for the transport alone (230). Memory and fresh energy: about 3 points at 3 bits,
  nothing elsewhere; they help 3-bit roundings and hurt containers.
- The memory c is computed without a probe on MLPs (218). The response and its moments are a matched pair: a map
  from one source with moments from another is worse than either law (220, 227).
- Thresholds: a_c above 1 for 1-bit containers, below 1 for GPTQ 3 bits, on four models, in two averaging forms
  (205, 209). Sign of the slope L under rounding = sign of the change of the hidden activations' energy, 27 MLPs
  of 27 on the 1.7B, late inversion included; why the 1.7B inverts is OPEN (212).
- In a container the lost response of an MLP is the share of its response carried by the removed neurons,
  computed from the mask and the original model: rank .95 to .98 over MLPs; too small at 1.0 b/w (.27 for .32)
  (212). Not yet put in the law: under test tonight (`theory10/mask/LINES-MASK.md`).
- Massive positions (a copy of position 0) exist and change energy statistics, not the laws' scores (208).
- The laws cost MORE coded passes than assembling the model (236); the assembled model on 32 train windows gives
  the validation KL within .9 % (232). The laws explain; they do not save passes.
- Sub-1-bit product result: WikiText-2 test perplexity 21.77 at .970 b/w on Qwen3-0.6B-Base, preregistered,
  against ShamAN-Q 22.96 (202). NOT shown: that the law explains why this recipe beats others.

## 3. FELL (do not rebuild on these)
A saturating form of the fresh energy (213, 214). Derivatives at the clean point for the response: second order
repairs the MLP map but not the KL; the no-probe law V2 drifts with the rate under 1 bit (227, 232). "Two objects
instead of three coefficients" adds up worse (220). The law choosing which matrices go to int4 on the 4B: KL
-15.5 %, MMLU 63.12 against 63.37, no gain; on MMLU's own prompts the pick is no nearer the original (222, 223).
K nearest lattice points re-ranked by the law, and "24 dimensions give more directional freedom": refuted on
the true Tetra set by two computations (231). A dose of compensation predicted by the law: inside the noise of
one calibration draw (228). A decision model (alpha, noise) beating the KL alone for top-1 on running text: its
one matched-KL test failed (230).

## 4. PUBLISHED (three audits of today: `priorart/A-propagation.md`, `B-compensation.md`, `C-decisions.md`)
The exact recursion and the interaction written as a second-order remainder, never modelled (2607.14630, which
also trains through the recursion at 1.125 bits); the three-term split with gains read on the ASSEMBLED run,
closed in scalar energy, at 3 bits, reporting no need of the interaction there (2608.08188); damage predicted
from pieces above 3 bits (HIGGS 2411.17525, Puzzle, 2611.12634 blind at 4 to 8 bits); compensation of inherited
error with a local or a stream target, strengths fixed, grid or closed form, the compensable share by layer
(CoreQ 2602.05902; LoaQ 2509.06297; GPTAQ; QEP); the margin model c m + b + noise FITTED on the compressed model,
cause of c < 1 stated unknown (2608.06564); flips as the square root of the KL (2610.00694); calibrate on the
target (2608.21019). NOT FOUND in 62 queries: the interaction modelled as a lost response read block by block; the
factor near 3 without it under 1 bit; blind KL and top-1 under 1 bit; amplitude, noise, share or strength obtained
BEFORE running the compressed model; a cause for the amplitude loss. Forbidden sentences: `theory10/lit/BORDER.md`
section 7.

## 5. Arrays on disk you may READ (no new run; CPU only, light)
Fitted maps and coefficients by group and arm: `duel/windows/`, `theory10/sat/windows/`, `theory10/swap/windows/`
(npz: `probe`, `co`, `val`), `theory10/resp/`, `theory10/ladder/` (table.csv with KL, top-1, cross-entropy);
`theory10/v5/d_cvr.csv` (c, r2, L, Q computed and read, by group); `theory10/direction/by_block.csv` and
`by_block_k.csv` (kappa, activation energies); `theory10/audit/`, `theory10/chen/massive/` (per-position arrays);
the ladder of laws with alpha and noise: `encoder-law/B/d/ladread.txt`; MMLU dumps with four logits a question:
`/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/docs/data/mmlu-dumps/`. Two finished notes on the encoder:
`encoder-law/NOTE.md`, `encoder-law/B/NOTE.md`.

## 6. Rules
Theory first: no new experiment, no GPU, no model loaded; you may read the arrays above with small CPU scripts
(nice 10, 2 threads, check `uptime` first, nothing under `theory10/ladder`, `theory10/mask` or `tetra4b` is
touched, no process you did not start is stopped). Never read the WikiText-2 test split; never open
Llama-3.2-1B or Pleias-350m (kept unseen for the blind test of whatever you predict). Label every statement:
IDENTITY, THEOREM (with its proof and assumptions), APPROXIMATION (with its assumptions and the size of what is
dropped), OBSERVATION (with the journal point or the file), CONJECTURE. Do not force a unification: say where it
breaks. English, no em dash, numbers labelled measured, computed or estimated. No personal or project-private
detail in any web query.
