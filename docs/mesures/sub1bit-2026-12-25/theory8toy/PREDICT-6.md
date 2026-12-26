# Frozen 07:50, before toyA.py. "Sum of the shifts": accumulate over the singles e(x) = sum_i [log q_i(x) - log p(x)] (no extra forward pass, memory of one logit array), then
Zsum = KL(p || softmax(log p + e)). It holds every pair term <u_i,u_j> of the second order, so it carries the coherence that S lacks. What it lacks: order 3 and up (response of a damaged group to inherited error).
A1 block 0 out: |Zsum/Zraw - 1| under 20 % on at least 5 of 6 rows, and closer than S on every row.
A2 all groups: Zsum above Zraw (damaged groups damp what they inherit); no band.
A3 with random signs the same sum (shifts of the +/- singles) gives the joint of that same draw, draw by draw: correlation over 24 draws above 0.8, block 0 out.
