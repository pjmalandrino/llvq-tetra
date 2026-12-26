# Frozen after singles_Q06_*.log (file date is the record; the clock times written in PREDICT-2 to 7 run ahead of the file dates by up to 20 min).
Known: my one-pass refit gives CE excess 1.054 (neurons) and 1.526 (products) for the recipe's 1.105 and 1.520. With A0 original the refit returns 3 % of the joint on neurons and 18 % on
products, while it returns the same 6 % of the block error ENERGY on both. kappa's container dependence is this 3 against 18.
Two candidates, tested on Q06 products by refitting `down` on a SUBSET of its columns only (seq3.py, the 1,488 neurons of largest output energy free, the others left as the map coded them):
K1 CAPACITY: a neuron container has 1,488 columns to refit, a product 3,072. If capacity is the cause the return (A0 original) falls from 18 % to under 9 %. Refuted if it stays over 13 %.
K2 FORGETTING: the refit returns L (move towards the unigram) and not N, and products carry more L. Requires: L(joint, A0 original) of products at least 1.8 times that of neurons, and at least 75 %
   of what the refit returns on products is L.
PLE, blind (splices being built, nothing read):
K3 the one-pass refit reproduces the recipe's containers: joint_seq(all, CE) products / neurons = 1.35 within 10 % (journal), and the return with A0 original is larger on products than on neurons by at least 6 points.
