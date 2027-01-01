# PREDICT-7, frozen Sun Dec 27 09:21:10 CET 2026, before profile_.py has run. This is the attack on my own statement.
Statement attacked: slope(d_e) = -A_k t with A_k a constant of the clean group k. The eight sources of mirror.py all spread their error over every block in about the same way, so A_k could be a constant of that profile.
Arms, random error of r3's sizes: all (reference), MLPs only, attentions only, blocks 0 to 8 only, a random factor per group (log-normal, sd .7).
| line | prediction (r3 energy, MLP and attention) | P |
|---|---|---|
| Y1 | rand: Spearman of A_k with "all" over .85 and median abs ln ratio under .25 | .7 |
| Y2 | MLPs only and attentions only: Spearman over .7, median ratio within a factor 1.5 | .5 |
| Y3 | blocks 0 to 8 only: slope still negative on 20 or more, median ratio within a factor 2 | .5 |
If Y1 fails the constant is dead. If only Y2 or Y3 fail, A_k is a constant for errors spread over the whole depth and the statement must say so.
