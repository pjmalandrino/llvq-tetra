# Frozen after ln_Q06_*.log (raw joints: neurons lambda .362 L .389 N .754; products lambda .526 L .940 N .930). PLE splices still being queued, nothing read.
Derivation. A single group's lambda (share of the prediction moved towards the unigram) is even in the error, hence second order, hence proportional to its loss s_i at leading order,
and second-order quantities of independent errors add: lambda_joint = c S. The cost of a common move is L(lambda) = V lambda^2 / 2. So L_joint = V c^2 S^2 / 2 : FOURTH order in the
error, S^2 at the assembly and only sum s_i^2 (about S^2 / G_eff) in the singles. That is why the map cannot show it. Q06: lambda / S = .339 and .314; L ratio 2.42 against (S ratio)^2 = 2.47.
K4 (PLE, blind) L_joint(products) / L_joint(neurons) = (S'_products / S'_neurons)^2 within 20 %. Refuted outside.
K5 (PLE, blind) lambda / S' of the two containers within 15 % of each other.
K6 (PLE, blind) the refit lowers L and does not lower N, on both containers.
K7 (Q06, neurons and products, amplitude) lambda(t) / S(t) is constant within 20 % for t in {1/2, 3/4, 1}: lamdial.py.
