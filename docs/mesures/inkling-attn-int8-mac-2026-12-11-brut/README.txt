Raw files of prereg inkling-attn-int8-mac-2026-12-11 (journal: ../inkling-attn-int8-mac-2026-12-11.txt).
a/: part a. manifest.json (attn_q8.py build: the 176 matrices, their errors, the digest), teacher_check.json and
teacher.log (the teacher logits written again, deviation 1), <arm>/w{i}.json and <arm>.log for k00_attnq8 and
attnq8_only, report.json and report.txt (attn_q8.py report: the arms, k00 and attn_int4_only, the pairing).
Part b: inkrun.sha256, all.sh and all.log (the sixteen scoring runs in one guarded job), <text>-<arm>.json, .log
(stderr then time -l), .machine (state before the run), .nll.json (NLL of every scored position). Texts: w0 to w5,
jw012, jw345 (the files of ../inkling-mac-fenetre-ppl-2026-11-27-brut/); arms: served, q8. pair.py and pair.txt: the
pairing, the band and the position-wise look.
