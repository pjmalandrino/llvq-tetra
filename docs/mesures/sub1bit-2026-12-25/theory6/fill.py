s=open("NOTES.md").read()
T2="""| | Q06 | SM | Q17 |
|---|---|---|---|
| c = real / moved, median over groups | 1.72 | 1.71 | 1.86 |
| 1 + alpha (sign in place / moved), median | 1.39 | 1.36 | 1.41 |
| real / sign in place, median | 1.21 | 1.24 | 1.28 |
| c of the linear part T, of the residual R (every third group) | 1.68, 1.58 | 1.61, 1.70 | 1.72, 1.78 |
| loss per unit of site energy, T over R, real / moved | 1.12 / .98 | 1.01 / .99 | 1.06 / 1.03 |
| T: share of the energy / of the loss, block 0 out | .33 / .27 | .30 / .22 | .26 / .24 |
| Spearman(c, tau), all groups | -.07 | -.30 | .00 |
| A0: loss of f, T alone, R alone, f moved | .267 .231 .019 .063 | .002 | .165 .135 .009 .024 |
| loss of -f over f: A0, median of the others | .34, .89 | .81, .89 | .17, .90 |"""
T4="""| N (nats, 4 windows) | Q06 | SM | Q17 |
|---|---|---|---|
| N of the joint, real | .849 | .954 | .903 |
| sum of N of the single groups, real (joint over it) | 1.381 (.61) | 1.624 (.59) | 1.199 (.75) |
| sum of the MOVED singles' loss (over N of the joint) | .623 (.73) | .791 (.83) | .505 (.56) |
| N of the joint of moved errors (over the sum of their N) | .789 (1.30) | 1.141 (1.48) | .686 (1.39) |
| moved errors, joint loss over sum of losses | 1.84 | 2.50 | 1.87 |"""
s=s.replace("@@T2@@",T2).replace("@@T4@@",T4).replace("@@T4b@@",".73, .83, .56.").replace("cost 1.8 to 2.5 times their sum","cost 1.84 to 2.50 times their sum")
s=s.replace("-.07 (Q06), -.30 (SM); Spearman(c, token share): .48, .37.","about zero on three models (table); Spearman(c, token share): .48 (Q06), .37 (SM).")
s=s.replace("""- A0 on Q06 is the exception and fits the conjecture on every line: tau .85, token share .74, c 4.3, T alone costs .231 of .267, R alone .019, and -f costs a third of f (0.34): that error is signal removed.""","""- A0 on the two Qwen is the exception and fits the conjecture on every line: tau .85 and .83, c 4.3 and 6.9, T alone costs .87 and .82 of the loss, R alone .07 and .05, and -f costs .34 and .17 of f: that error is signal removed.""")
s=s.replace("3.2 % (Q06), 2.5 % (SM) of S. The joint has 52 %.","3.2, 2.5, 2.1 % of S (Q06, SM, Q17). The joint has 52, 52, 48 %.")
s=s.replace("f .152, -f .144 (SM). So 73 % and 97 %","f .152, -f .144 (SM); f .136, -f .061 (Q17). The even part is 73, 97 and 72 %: that much")
s=s.replace("of the forgetting of single groups does not come from missing signal","of the forgetting of single groups does not come from missing signal").replace("With A0 in, Q06: .246 and .104.","")
s=s.replace("(56 % on Q06, 77 % on SM, for 33 and 30 % of the energy), but in the final-state frame only 38 % on SM. Frame-dependent: not a law.","(56, 77, 45 % for 33, 30, 26 % of the energy; Q06, SM, Q17, block 0 out), and in the final-state frame 38 % on SM. Not a law.")
s=s.replace("""- Moved errors, assembled, forget as well: L = .356 of 1.145 (Q06), .834 of 1.975 (SM). Free error is not "the N".""","""- Moved errors, assembled, forget as well: L = .356 of 1.145 (Q06), .834 of 1.975 (SM), .258 of .943 (Q17). Free error is not "the N".
- WHAT SURVIVES of (ii), kind by kind. Joint of one kind of cut, linear part taken out at every site (map fitted on the clean stream):
  | L, real -> R only | Q06 | SM | Q17 | N, real -> R only | Q06 | SM | Q17 |
  |---|---|---|---|---|---|---|---|
  | MLP cuts | .067 -> .016 | .364 -> .156 | .065 -> .006 | | .706 -> .743 | .942 -> 1.596 | .872 -> .743 |
  | attention cuts | .483 -> .041 | .283 -> .056 | .269 -> .025 | | .646 -> .332 | .515 -> .355 | .554 -> .205 |
  L falls by 57 to 92 % in six cases of six. For MLP cuts N does not follow (that is F3 of the brief, reproduced without a refit); for attention N falls by 31 to 63 % too, so the linear part is not "L only".
  T alone does not make that L: it gives .69, .69, .45 of it for MLP and .22, .18, .14 for attention. So the linear part is NECESSARY to the assembled forgetting, not sufficient. Exploratory: this table was not predicted.
  With both kinds together: L .923 -> .651, 1.039 -> 1.927, .819 -> .163: no rule.""")
s=s.replace("1.77 -> 2.07 (Q06), 1.99 -> 5.75 (SM). Part","1.77 -> 2.07 (Q06), 1.99 -> 5.75 (SM); on Q17 it helps, 1.72 -> .99. Part").replace("(which the recipe does). My prediction H REFUTED.","(which the recipe does). My prediction H fails on Q06 and SM, holds on Q17.")
s=s.replace("and tt far above","and tt above").replace("(.93 of its loss is its linear part (Q06)","(.93")
open("NOTES.md","w").write(s)
