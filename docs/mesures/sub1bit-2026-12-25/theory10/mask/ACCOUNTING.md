## Accounting: which coded weights are run, on which stream
Asked on 2026-12-28 at about 18:00 (prior-art reading, journal 234), after PREDICT-MASK.md was hashed; it changes no line. Corrected at 19:30 after LINES-MASK-ADDENDUM-1.md. Read from the code (*computed*, not timed). One "pass" = one coded group (attention or MLP) on 32 windows. "Displaced" = the stream moved by the law's OWN predicted error; no law ever sees the true error.
| law | coded, clean stream, validation | coded, clean stream, train | coded, displaced stream, train | coded, displaced stream, validation | passes a group | over the assembled model's one pass a group |
|---|---|---|---|---|---|---|
| assembled model | | | | 1 (its true stream) | 1 | 1 |
| plain sum | 1 | | | | 1 | 1, plus about N/2 passes of the original a group |
| K0 | 1 | | | | 1 | 1 |
| V2 | 1 | 1, plus one second-order derivative there | | | 2 and a derivative | 2 and a derivative |
| **V1** | 1 | 1 | **none** | | 2 | 2 |
| C1 | 1 | | | (2 assembled arms, once, for the constant) | 1 | 1, plus about N/2 passes of the original a group |
| F | 1 | 1 | **1, every group** | | 3 | 3 |
| v4 | 1 | 1 | **3, every group** | | 5 | 5 |
| MA, MA1, MR, NS | 1 | 1 | **1, attention only; MLPs none** | | 3 attention, 2 MLP | 2.5 |
| MAd | 1 | 1 | 1, attention; and the coded DOWN matrix on displaced activations of the original | | 3 attention, 2 MLP and one matrix | about 2.7 |
| **MB** | 1 | 1 | **none** | | 2 | 2 |
- **MA and MB: no coded MLP is run on a displaced stream, but that sentence does not say much.** I first wrote that the reviewer's objection does not apply to MB. **That was wrong** (referee, unify2/CRIT/NOTE.md, attack 2). For neurons deleted and nothing else changed, G minus the removed neurons' answer IS the pruned block's answer at the displaced stream. MA and MB therefore compute the coded MLP's displaced answer under another name, from the original weights and the mask; they leave out only the coding of the kept gate and up and the refit of down. They are closer to an assembled pass of the MLPs than F, whose probe is boiled down to one linear map read on other windows.
- MB still runs nothing of the coded ATTENTION on a displaced stream, but it gets there by putting its loss at zero.
- **V1 is the law that evaluates neither the coded nor the pruned block on a displaced stream**, on any window. It was missing from the first version of this table.
- C1 needs two assembled models to read its constant, then one pass a group and the singles.
- F's one probe is taken at the displacement of v3's train stream, not of its own (as in the duel). MA's is taken at MA's own.
- Counted once: the code runs some clean passes twice for convenience; that is not a need of the law.
- No law runs a coded group on a displaced VALIDATION stream. All of them but the plain sum run the ORIGINAL model on it (one pass a group and a draw, 2 draws), and on the train stream too when they have one.
- The reviewer's point holds for F and v4 too: they read the coded group at a displacement computed by recursion. With the exact error in place of the law's, that recursion IS the assembled forward pass. What keeps them apart from it: the windows (train, not validation) and the summary (one linear map, one or two numbers a group). It is a difference of degree. It does not hold against V1, V2 or K0.
- None of the laws is cheaper than assembling the model: their use is to explain, not to save passes.
