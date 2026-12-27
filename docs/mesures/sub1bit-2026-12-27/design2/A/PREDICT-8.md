# PREDICT-8, frozen after the 1.7B block 20 MLP was read and before the follow-ups (design2/A)

Read: Qwen3-1.7B block 20 MLP, mix (gate, up in the 35-bit word at 1.458 b, down in the 48-bit word, 3,624 neurons
against 2,976) -12.9 % KL at 10 se; on the 0.6B mix read -2.7 % (block 3) and +1.1 % (block 26).
Follow-ups, map protocol, same code:
1. 0.6B block 20, mix: -1 to -8 % (central -4 %).
2. 0.6B block 20, mixd7 (all three in the 35-bit word, more neurons): within +-5 % of cur, and not better than mix.
3. 1.7B block 9, mix: -6 to -15 % (central -10 %); mixd7 worse than mix; mix3 (gate, up in the 23-bit word,
   0.958 b) worse than mix.
