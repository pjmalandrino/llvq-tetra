# Frozen 07:44. Known: Q06 raw assembly, joint / S' = 1.10 neurons, 1.15 products. The raw assembly does NOT separate the containers (H3 refuted), so kappa's
container dependence (.925 against .809) is made between the raw splices and Z0, by the closed forms. Two candidate places:
 (own) the map's own single: its `down` is solved with a tiny damping (fd.DAMP) and coded; the recipe solves with a ridge of 0.1 of the mean diagonal. If the map's products
       are damaged by an ill-conditioned solve, S itself is inflated for products and kappa_products is low because of the denominator.
 (seq) the refit on the inherited error returns more for products than for neurons.
Runs: seq2.py own / seq for both containers, singles.py. No number of these was read.
R1 own ridge: sum of MLP singles falls by at least 8 % for products and by at most 3 % for neurons. Refuted otherwise.
R2 with the own-ridge singles as denominator and the sequential refit as numerator, joint_seq / S'_own of the two containers agree within 6 %. Refuted otherwise.
R3 joint_seq(all, CE) reproduces the container ratio of the recipe, Z0 products / Z0 neurons = 1.376, within 8 %.
