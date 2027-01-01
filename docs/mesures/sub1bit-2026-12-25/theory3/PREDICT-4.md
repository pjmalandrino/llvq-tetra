# Fourth file, frozen 2026-12-25 about 21:05: Llama-3.2-1B, whose weights are not on this Mac
Read after the fact on three models (s8.log): KL of one group cut alone = D_l nats, D_l = E_l x share_l, E_l the map's column E, share_l = energy of the group's
output over the energy of the stream just after it is added (validation text, position 0 left out). No fitted constant: median ratio 0.99, slope 0.97,
log-sd 0.56 over 152 groups (last 4 blocks left out, both containers in float).
On Llama, blocks 0 to 11, attention in products and MLP in neurons, float, median KL over the map's windows (the map is already read; only the shares are unknown):
1. median of KL/D in 0.6 to 1.7; 2. log-sd of KL/D under 0.8, and under that of KL/E; 3. the attention share at block 0 is the largest attention share
of the model, at least 3 times that of any block from 1 to 11, and lies in 0.2 to 0.8. Refuted if 1 or 2 fails.
Cost: one CPU pass of 3 windows once the weights are here.
