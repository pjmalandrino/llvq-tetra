# Sealed predictions, lead G-general (any perturbation of the parameters)

Written before any array, weight or model output was read by me for this lead. Read so far: COMMON.md, unify2/SYNTHESIS.md,
DOSSIER.md, the notes M1, M3, parts of M2 and CRIT, priorart/E, the second reader's report (sections 1 to 4, 7, 8), journal
points 251 to 253, the config.json of Qwen3-0.6B-Base (sizes only), three loader scripts (code only). No npz, csv, pt or
safetensors file was opened. The hash is local (shasum -a 256), with no outside stamp.

Every perturbation below is NOT a quantisation, except the noise control. All are built from the weights alone.

## Experiment GEN-1 (needs: the ORIGINAL Qwen3-0.6B-Base on CPU; no coded weight, no download, no GPU)

Text: WikiText-2 validation (never the test split), 8 windows of 512 tokens (`cache/ids_da87bfb608c1_validation.npy`, the first
8 x 512 ids). Position 0 is restored to its clean value after every block and is out of every sum and of the KL.
Passes per arm: one assembled pass (the perturbed model), one "K0" pass (the original model with the arm's CLEAN errors
e_k = Fhat_k(h_k) - F_k(h_k) added at each perturbed group), and re-evaluations of single MLPs on stored inputs. One clean pass
is shared.

Arms, on the 28 MLP writers (`down_proj`, 1024 x 3072) unless said, everything else original:
- SHR+: down x 0.8.  SHR-: down x 1.2.
- RANK: down replaced by its best rank-512 approximation (plain SVD, no data).
- MAG: the 50 % smallest |entries| of each down set to zero (threshold per matrix), no rescale.
- NOISE: down + iid Gaussian noise, Frobenius energy per matrix equal to the energy MAG removes, torch seed 0.
- DEL: the 50 % of hidden neurons with the smallest column norm of down deleted (columns set to zero), no refit.
- ALL.7: the 56 writers (every `o_proj` and `down_proj`) x 0.7, with the embedding OUTPUT multiplied by s in {1, 0.85, 0.7}
  (a hook on the embedding output: the unembedding is tied and must not move).  MLP.7: the 28 down x 0.7, s = 1.

Readings, per arm and per MLP l = 1..27 (MLP 0 inherits no gap), at the arm's own assembled gap, with the token weights
w_t = 1/|h_t|^2 (the law's weighting; plain sums reported beside):
kappa = -<I,G>/|G|^2, D = |I|^2/|G|^2, Y = |Ghat|^2/|G|^2, chi = kappa/D; the clean static loss kappa_g = -<e,g>/|g|^2;
from the weights alone phi_F = |W - What|_F^2/|W|_F^2. KL = mean over positions 1..511 and windows of KL(p || q), full
vocabulary. R = KL(K0 pass)/KL(assembled pass).

### Gates (identities of the note; a failure is a bug, not a refutation)
- G1. SHR+, SHR-: kappa = +0.2, -0.2 within 1e-3 on every MLP.
- G2. RANK: with Pi the projector on the 512 dropped LEFT singular directions, |I + Pi G|^2/|I|^2 < 1e-4 and chi in
  [0.999, 1.001] on every MLP (the lost-response map is that fixed projector of the stream, whatever the gap; no remainder).
- G3. ALL.7 with s = 0.7: KL < 1e-3 nat (a global rescale is a symmetry of a pre-norm network).

### L1. The class is set by the type (medians over the 27 MLPs)
- NOISE: |kappa| <= 0.02 and chi <= 0.25. KILL: |kappa| > 0.05.
- MAG: chi >= 0.70 and kappa/phi_F in [0.6, 2.5]. KILL: chi < 0.40, or kappa/phi_F outside [0.4, 4].
  (Same Frobenius error as NOISE by construction: the two differ by their class alone.)
- DEL: chi in [0.85, 1.25]. KILL: outside [0.70, 1.50].
My odds: NOISE .85, MAG .65, DEL .75.

### L2. The gap enters through a second moment only, and the clean one is a usable stand-in (medians over MLPs)
- RANK, MAG, DEL: kappa/kappa_g in [0.8, 1.6]. KILL: outside [0.6, 2.2] on two arms of three.
- RANK: kappa_g < kappa on at least 20 MLPs of 27, and kappa/phi_F <= 1.10 (the signal is more aligned with the writer's
  strong directions than the response to an inherited gap, and that response is not less aligned than an isotropic one).
  KILL: kappa_g < kappa on fewer than 14 of 27, or median kappa/phi_F > 1.30.
My odds: first line .6, second .55.

### L3. Accumulation along depth follows the sign of kappa (R = K0 over assembled KL)
- SHR+: R > 1.10. KILL: R <= 1.00.   SHR-: R < 0.90. KILL: R >= 1.00.
- RANK: R > 1.05. KILL: R <= 1.00.   DEL: R > 1.20. KILL: R <= 1.00.
- NOISE: R in [0.85, 1.15]. KILL: outside [0.75, 1.33].
- Over the six arms SHR-, NOISE, MAG, RANK, SHR+, DEL: Spearman rank correlation between the arm's median kappa and R at
  least 0.8. KILL: under 0.5.
My odds: SHR+ .8, SHR- .7, RANK .7, DEL .8, NOISE .75, rank line .65.
The hypothesis used is NOT part of the class: (2 - kappa) b > -2a for the original's response on this model (b its energy over
the gap's, a its projection on the gap), true on the 0.6B for quantisation gaps by M2's reading; a failure of SHR+ and DEL
together would say it fails for coherent gaps.

### L4. More perturbation, less damage (the symmetry, as a decision)
- KL(ALL.7, s = 0.85) < 0.5 x KL(ALL.7, s = 1). KILL: >= 0.8 x.
- KL(ALL.7, s = 1) < KL(MLP.7): shrinking the 28 attention writers ON TOP of the 28 MLP writers lowers the damage.
  KILL: KL(ALL.7, s = 1) >= KL(MLP.7).
My odds: .8 and .7.
What a rival says: the plain sum of single-group damages can only grow when more groups are perturbed, so it has the second
line wrong by construction; K0 is exact on G3.

## Experiment GEN-2, designed, NOT run by me (needs: the weights of Qwen3-0.6B, the chat model, already in the cache;
one clean pass of the base, one assembled pass, one K0 pass; the main session's yes, since it is neither the original nor a
coded file)

The fine-tuning delta tau = theta(Qwen3-0.6B) - theta(Qwen3-0.6B-Base), base = "original", applied to every linear weight
of the 28 blocks (embedding and norm gains kept from the base). Condition: median over matrices of |tau|_F/|W|_F under 0.3
(if not, the lines are void and that is itself the finding).
- F1 (class). At the delta's own assembled gap, MLP writers alone read: median |chi| <= 0.25 (a delta is an ADDED term:
  Y = 1 + D within a quarter of D, no response lost or gained in the mean). KILL: median |chi| > 0.5.
- F2 (sign, from the weights). sign(kappa_l) = sign(1 - |W_ft|_F^2/|W_base|_F^2 + |tau|_F^2/|W_base|_F^2) of the same
  down matrix, on at least 18 MLPs of 27 among those with |chi| > 0.1 (if fewer than 8 qualify the line is void).
- F3 (accumulation). R = KL(K0)/KL(assembled) < 0.90: deltas trained together add up constructively, the transport of
  their clean effects understates the joint change. KILL: R > 1.10.
My odds: F1 .55, F2 .5, F3 .55.

## Experiment GEN-3, designed, NOT run by me (needs: an assembled container on disk, two assembled passes on the bench)

For the 0.6B containers at 0.5 and 1.0 b/w: multiply the embedding output by s = 1 - qbar, qbar the write-energy-weighted
mean over groups of the clean static loss -<e,g>/|g|^2 (from arrays the bench already has). Predicted: the assembled KL at
s is LOWER than at s = 1 on both containers (same windows, paired). Predicted size: small, 0.3 to 5 %. KILL: higher on both.
My odds: sign .6; a gain above 1 %: .35.
