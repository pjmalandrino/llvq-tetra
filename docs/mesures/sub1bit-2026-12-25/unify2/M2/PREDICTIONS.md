# PREDICTIONS of the dynamics note (unify2/M2), frozen before any array that could decide them is read

Author: mathematician M2 (the dynamics). Read so far: unify2/DOSSIER.md, v4/V4.md, FINDINGS.md points 171 to 237
(text), duel/laws.py, duel/arm.py and the head of threshold/probe3.py (code), the HEADERS and array shapes of the
files of DOSSIER section 5, and the first twelve lines of the ORIGINAL model's dump mmlu-4b-f16-FULL.csv (format).
No value of any coded arm's array, of ladread.txt, of any groups.csv or of any coded MMLU dump has been read.
Known to me from the journal text and declared where it weakens a line: the cell medians of point 181, the
ranges of points 185 and 205, the four (alpha, noise) pairs of point 228, the two alphas of point 230.

## The three statements they come from (derived in NOTE.md)

T1 (neutral radial mode, THEOREM for pre-norm groups). A group reads its input only through the normalised
   stream, so every field of the law (the response G, the error field E, the interaction I, the hidden drive)
   is a function of the DIRECTION of h + d. The displacement a group sees is the arc theta between h and h + d,
   which is bounded; for d orthogonal to h, tan(theta) = sqrt(t), t = |d|^2 / |h|^2.
T2 (readout, IDENTITY per token). After the final norm, coded logits = cos(theta_N) * original logits
   + sin(theta_N) * zeta, zeta the logits of the unit noise direction. Amplitude kept and noise are one angle
   and one shape constant r = E|zeta|^2 / E|z|^2, not two free quantities.
T3 (coherent part, THEOREM at first order plus one assumption). The odd slope L of a group's own error energy
   along the inherited gap is carried by the COHERENT part of the gap, the part lying in the span of the clean
   writes of the same token; the rest of the gap enters at even order only (in the mean).

## P1. The readout line (testable today on the MMLU dumps and on encoder-law/B/d; no run)

Definitions, per coded arm against the f16 dump of the same model and the same harness, on the same questions:
z_i, zt_i the four letter logits of question i minus their mean over the four letters;
alpha = sum_i <zt_i, z_i> / sum_i |z_i|^2 ; rho_E = sum_i |zt_i|^2 / sum_i |z_i|^2 ; NSR = rho_E - alpha^2 ;
r = NSR / (1 - alpha^2).
Statement: NSR = r (1 - alpha^2) with r a constant of the model (weakly of the coder family), that is, in the
plane (alpha^2, rho_E) the arms of one model lie on one straight line through the point (1, 1).
Lines:
 P1a  Over all FULL-census coded arms of the 4B, 8B and 14B with 1 - alpha^2 >= .02, the least-squares slope of
      ln NSR on ln(1 - alpha^2), with one intercept a model, lies in [.75, 1.25]. REFUTED outside [.60, 1.40].
 P1b  Inside each model with at least three such arms, max r / min r <= 2.0. REFUTED above 3.0 on any model.
 P1c  Same law on running text, eight ladder arms of the 0.6B (encoder-law/B/d, the measured rows): with the
      file's own alpha and noise, noise^2 proportional to (1 - alpha^2): log-log slope in [.70, 1.30].
      REFUTED outside [.50, 1.50]. Declared: point 228 gave me four pairs, two of them on corrected arms that
      are not in the ladder; on those four, noise^2 / (1 - alpha^2) spans a factor 1.9.
 My odds: P1a .55, P1b .45, P1c .55.
What a failure would mean: the output noise is not the lost amplitude seen through the final norm; amplitude
and noise are then two independent outputs of the propagation and level 3 needs both.
What a success adds beyond the journal: it explains why a decision model fed by (alpha, noise) could not beat
the KL alone at matched KL (point 230, control 4): at fixed r the pair has one degree of freedom.

## P2. The norm's share of the sub-linear odd part (testable today on threshold/, shuffle/, theory10/scale/
##     groups.csv; no run)

Definitions, per (model, coder, group), raw error, displacement d of the group's own upstream coder:
L(s) = (r2(+s) - r2(-s)) / 2, ratio_L = L(1) / L(.25), deficit = 4 - ratio_L, t = t_mean at scale 1.
Statement (T1, arc form, no parameter): if the odd part is linear in the ARC, then
ratio_L = arctan(sqrt(t)) / arctan(sqrt(t) / 4), about 4 (1 - .31 t).
Lines, on the groups with |L(.25)| >= .005 (so that the ratio is not noise), all models and coders pooled:
 P2a  Spearman rank correlation between deficit and t is at least +.30. REFUTED under +.15.
 P2b  median(predicted deficit) / median(measured deficit) lies in [.5, 1.5]. REFUTED outside [.33, 3].
 Declared: I know the cell medians of point 181 (ratio_L 2.9 to 4.3) but not t; the same medians give a
 ratio of Q near 16 where the arc would give ratio_L squared, so the even part is NOT claimed: its own
 fourth-order term is of the same size as the norm's. My odds: P2a .50, P2b .30.
What a failure would mean: the saturation of the odd part is a property of the blocks, not of the norm; the
exact norm (point 227, Z4) then matters for another reason than the bounded arc.

## P3. The odd slope lives in the span of the clean writes (needs a forward pass; for a family never opened,
##     Llama-3.2-1B or Pleias-350m, or first on the 1.7B where the late inversion sits)

Set-up: 3-bit grouped rounding (and 4-bit on the 1.7B), every group coded, true inherited gap d_k at each MLP
k >= 4. Per token split d_k = dW + dP, dW the orthogonal projection of d_k on the span of that token's own
clean writes {h_0, g_0, ..., g_(k-1)} (at most k + 1 directions among D), dP the rest. Read the odd slope L of
the MLP's raw error energy at scale .25 with d_k, with dW alone, with dP alone.
Lines:
 P3a  L(dW) has the sign of L(d_k) on at least 80 % of the MLPs, and median L(dW) / L(d_k) >= .6.
 P3b  median |L(dP)| / |L(d_k)| <= .4, although dP carries the larger share of |d_k|^2 (line void on a
      group where dW carries more than half of |d_k|^2).
 P3c  On the 1.7B with 4-bit rounding, the positive slopes of the late MLPs (point 205) are carried by dW too
      (sign on at least 11 of 14).
 REFUTED if P3a fails by the point on the unseen family. My odds: P3a .55, P3b .45, P3c .50.
What a failure would mean: the contraction of point 177 is not a loss of signal but a generic effect of noise
on the blocks; the two-moment closure of NOTE.md (amplitude, noise) then has no ground, and no scalar closure
is left.
