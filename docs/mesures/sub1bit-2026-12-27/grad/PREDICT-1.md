# PREDICT-1, frozen Sun Dec 27 08:27:14 CET 2026, before meas.py has produced any number
Verdict expected: the contraction is a loss of the signal the clean network reads (H1 with a selectivity condition), not a property of the coder's own error; GPTQ attention is the exception because of its S, not its d.
Setting: Qwen3-0.6B-Base, train windows of 256 tokens, 4 read, 96 for the maps, position 0 out. r3 = rounding 3 bits, groups of 128; g3 = GPTQ 3 bits. 27 MLPs and 27 attentions (block 0 out). "Slope" = predicted d/ds of r2 at s = 0 = 2 <G, d> / K(x,x). Medians over groups.
Already seen on disk (not predictions): groups_q.csv: r2 - 1 at scale .25, raw error, d / -d: r3 MLP -.038 / +.062, g3 MLP -.058 / +.132, r3 attention -.046 / +.079, g3 attention +.034 / -.022. The refit doubles the effect for r3 (residual -.085).
| line | prediction | range | P |
|---|---|---|---|
| L1 linear regime | odd part of r2 over (s x slope), raw | .97 to 1.03 at s .1, .90 to 1.10 at s .25 | .85 |
| L2 g.h = 0 | largest token cosine between G and h | under .01 past block 1, slope along h under .01 | .85 |
| L3 (H4) | raw slope negative on r3 MLPs, on at least 20 of 27; share of the refitted slope present in raw | .3 to .7 | .7 |
| L4 twin | a random Gaussian error of r3's group sizes, under r3's d: raw slope over r3's | .67 to 1.5, MLP and attention | .75 |
| L5 exception | r3's error under g3's d contracts in attention (negative slope); g3's error under r3's d does not (slope over half less negative, or positive) | both | .6 |
| L6 direct source | share of <G,d> carried by A_D (what each upstream group's own clean answer predicts of its write error) | over .7, r3 and g3 MLPs, raw | .65 |
| L7 transported source | share carried by the coders' explained parts carried through the network, r3 MLPs | .5, range .1 to .9 (g3 the same) | .5 |
| L8 linear in h | share carried by the part of d linear in the token's clean stream | over .7 | .65 |
| L9 mean | the part of d common to all tokens has a POSITIVE slope for r3 (other/-other on disk says so) | sign | .7 |
H1 dies if L6 and L8 are both under .3. H2 (upstream residuals pointed at this group's S) dies if B_D carries under .3.
