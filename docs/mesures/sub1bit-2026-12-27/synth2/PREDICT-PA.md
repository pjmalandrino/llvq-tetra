# PREDICT-PA: passive or active residual. Frozen before any PA measurement (pa.py has never been run)
Definitions: in the assembly, group k writes explained part + eps' (explained = -Q g + b|h| - Q'G, the fits of v3, frozen). eps' = al eps + w position by position, w orthogonal to the residual eps of the original stream: the FRESH part.
- PASSIVE: w is a draw that knows nothing of the other groups' errors. ACTIVE: w (or eps') is oriented so as to reduce the damage of the errors that arrive.
Channel kept apart: arXiv 2609.11716 (point 153) claims that a trained block opposes the inherited error through its RESPONSE, absent at random init. That channel is G and Q'G here and stays untouched in every arm of PA. PA is about the residual only.
## Tests
(b) match: w replaced by w~, read from the same coded group on the same h with a mismatched displacement (another position, or another window at the same position) brought to the norm of d, then to |w|. Energy and memory of eps are unchanged at every position. 4 draws of each kind, 8 windows paired. raw (whole eps' replaced) and gauss are secondary: they also change memory, energy or shape.
(a) cross = sum over groups of <m_k, eps'_k>, m_k the KL gradient after group k in the assembly without eps'_k: slope of the OTHER errors only, no self term. Floor: eps'_k rolled across positions, 8 draws.
## Rule
ACTIVE: match raises the KL by at least 5 % of the assembled KL with BOTH mismatches and by at least 3 standard errors (windows), AND cross is at most -5 % and 3 standard errors under the floor mean.
PASSIVE: |change of match| under 5 % for both mismatches and the 2-standard-error interval inside +-7 %.
Otherwise: NOT SEPARATED (stated with the numbers). If (a) and (b) disagree: not separated.
## Probabilities (trained network, 1-bit neurons)
Passive .55, active .25, not separated .20. Reasons for passive: v3, whose fresh part is Gaussian, lands within 10 % on most arms; removing the residual costs nothing net. Reason for active: v3 is low by 9 % on the 0.6B neurons and I do not see how a passive draw would be too CHEAP; if anything that argues against active.
Ordinary arm: same verdict as the 1-bit kind, .75.
## Random twin
Passive reading: match and cross within the floor, as on the trained network. Active and learned: the trained network passes the ACTIVE rule and the twin does not (|change| under 5 %, cross within 3 standard errors of its floor). If both networks pass the ACTIVE rule, the effect is a property of the architecture or of the read-out, not learned. My probability that the twin shows |match change| under 5 %: .80.
## Sanity
Roll 0 gives the assembly back within .5 %, else the run is void.
