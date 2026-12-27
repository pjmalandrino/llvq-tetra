# PREDICT-7, frozen before the Qwen3-1.7B runs (design2/A)

Block 20 of Qwen3-1.7B-Base, 1.0 b/w asked, map protocol on CPU (map: MLP neurons coded 0.0219 / float 0.0154;
attention products coded 0.0100 / float 0.0044).
1. Gate: coded and float rows within 10 % of the map.
2. MLP coding share (coded - float) / coded: 25 to 40 % (0.6B blocks: 22 to 39 %); attention coding share 45 to 60 %.
3. orac coded (300 steps): 0 to -8 % against the coded neurons; mix (gate, up at 1.46 b, down 2 b): within +-6 %.
