# Origin of compressibility: common frame (main session, 2026-12-29)
QUESTION (operator and second reader): does training itself create compressibility? Which properties acquired
during learning make a network compressible and tolerant to perturbations, and are they linked mathematically?
Chain to fill: learned structure -> local sensitivity -> propagation -> decision. The lab has worked the last two.
Three properties to keep APART: concentration of the response (where the function sits), redundancy (correlation
between units' contributions), absorption (what becomes of a given local error downstream). A network that makes
less error is not a network that absorbs error better: always compare at EQUAL local (clean) error.
Record to start from: journal `/Users/pjmalandrino/llvq-sub1bit-runs/FINDINGS.md` points 293, 294, 304 (class
test, levels and the pair pruning / SVD cut: same clean error .149, same lost response .149, joints .66 and 1.89
nat), 294 (trained against Gaussian weights: removing half the neurons costs .23 against .47 of the response;
ONE mathematician's word, one model, NOT recounted, and the "random" twin is Gaussian weights of the same sizes,
not the network before training); `unify3/SYNTHESIS-2.md` part A; `unify3/H-curve/NOTE.md`, `unify3/A-weights/NOTE.md`.
RULES: sealed predictions with kill lines, hashed with `date`, before any array that decides them; primary
statistic over windows named in advance (window median, mean beside); labels measured / computed, blind or not;
English, no em dash; a clean negative is a full answer. Machine: `/Users/pjmalandrino/llvq-sub1bit-runs/venv/bin/python`;
GPU only under the lock `encoder-law/GPU-BUSY` taken atomically (noclobber, your PID; wait on the PID inside),
released between stages: other jobs share it; CPU 2 to 4 threads, nice 10; `memory_pressure -Q` above 40 %;
disk: keep your footprint under 5 GB and delete intermediates; nothing under /private/tmp; write only in your own
directory; stop nothing you did not start; NO download, no network; never the WikiText-2 test split.
Report to "main" by SendMessage: a checkpoint at the seal, a final report with the verdict first.
