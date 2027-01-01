cd ~/llvq-sub1bit-runs/autoquant/sub1/s32/out; cp smoke/REPORT.tmpl REPORT.md; python3 smoke/fill.py; python3 - <<'P'
import pathlib
p=pathlib.Path('REPORT.md');s=p.read_text();v=pathlib.Path('smoke/verdict.txt').read_text().split('=====')
p.write_text(s.replace('@@VERDICT@@',v[0].strip()).replace('@@RISKS@@',v[1].strip()))
P
grep -c "@@" REPORT.md
