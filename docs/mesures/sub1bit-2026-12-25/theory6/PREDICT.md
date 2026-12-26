# theory6 predictions, file 1 (2026-12-26, about 01:45 CET), written before any computation of mine
Seen before writing: the NOTES of theory4a, 4b, 5, FINDINGS 120 to 130, theory5/comp.log (sums of singles and joints, real and moved). NOT seen: any split of a single error into parts, theory2/pair_*.npy per group, any Pleias file.

## Statements I hold on paper before measuring
At second order in the error, KL = 1/2 E sum_st f_s' M_st f_t with M the output metric pulled back at the site, a function of the context.
S1. A real error costs c times the moved one with c = 1 + alpha + beta. alpha = covariance between M_tt and f_t f_t' (own token); beta = the terms s != t (coherence between positions).
    A random sign a position, in place, removes beta and keeps alpha; the roll with signs removes both. Neither term is the projection of f on the stream. So c is NOT a function of the tied (linear) fraction. The conjecture's (iii) should fail as an identity.
S2. Moving an error does not remove its tied part, it makes it free at the same energy: moved loss = price of the WHOLE energy, not of the free part.
S3. lambda of one error is second order in its size, L is second order in lambda: a single group's loss is nearly all N. L is made by the assembly, it is not a part of any group.

## Predicted
A. (partly known from comp.log) Sum of moved singles over N of the joint, same windows: 0.50 to 0.85 on Q06, SM, Q17: outside the 15 % the conjecture needs.
B. Sum over groups of L(lambda_k) is under 6 % of S on the three models (block 0's attention included), for a joint share above 50 %.
C. sign in place over moved (1 + alpha), median over groups: 1.2 to 1.5; so both alpha and beta are at least 15 % of the moved loss. Sign flip of the whole error (-f): median KL(-f)/KL(f) in 0.8 to 1.2 outside block 0.
D. tau_k = share of the error's energy that is linear in the stream (held-out). Conjecture: the residual part has c = 1. Mine: c of the residual part is above 1.3 in median, and Spearman(c_k, tau_k) is under 0.5 on at least two models of three.
E. Repaired share of a group (theory2/pair_*.npy) against tau_k: Spearman between 0.2 and 0.7 on Q06 and SM (conjecture: a clean ranking, above 0.8).
F. Block 0's attention has the largest tau of all attentions on both Qwen (known: .85, .83) ; not on trial.
G. "N rises under repair" is a change of metric, not new error: take n = log q - log p_lambda from the unrepaired model, put it on p_lambda' of the repaired one; the KL so computed gives N after repair within 10 % (0.917 on Q06, 1.152 on SM).
H. Joint with the linear part of every fresh error removed at its site (ideal linear refit): L falls by more than half; N changes by less than 20 %.
I. Global stage on CN_s0: the best linear map of the final state (closed form, held out) recovers under 50 % of the KL the stage gains; per-channel gains and offsets under 25 %. If above, the stage is post-processing.
J. Global stage as a projection (R9 of theory4a): |e_before - e_after|^2 = |e_before|^2 - |e_after|^2 within 25 % in Fisher energy. If the left side is much larger, the stage does not only remove, it replaces one error by another.
