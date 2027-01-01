# theory6 predictions, file 3 (2026-12-26, about 01:56 CET). "Tied to the token" as the conditional mean of the error given the token alone.
Seen before: split_s.log (SmolLM2: c does not follow the linear fraction; the linear part carries 77 % of lambda with 30 % of the energy). Q06 and Q17 of split.py not seen.
Token share tt_k = unbiased estimate of E|E[f|token]|^2 / E|f|^2 from pairs of equal tokens (36 training half-windows).
P. tt of block 0's attention above 0.5 on Q06 and Q17; median of the other groups under 0.3; on SM block 0's attention also above the median.
Q. Spearman(c_k, tt_k) under 0.5 on Q06 and SM: this definition does not carry c either.
R. On Q06 and Q17 the linear part T carries at least 60 % of lambda with 20 to 40 % of the site energy outside block 0 (as on SM), and costs the same per unit of site energy as the residual part within 25 %.
S. Joint, attention only: real over sign-in-place above 1.4 on both; joint, MLP only: within 0.75 to 1.15.
