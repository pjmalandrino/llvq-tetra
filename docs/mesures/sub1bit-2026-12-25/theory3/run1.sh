PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; cd ~/llvq-sub1bit-runs/theory3
g() { nice -n 10 $PY s3.py "$@" 2>&1 | grep -vi "loading\|fetching"; }
g smol text val,c4,dclm,gsm8k,arc,docs_en,french,python,rust 5 > k_smol.log
g q06 text,identity:0.2,self:0.2,merge:0.2,uniform:0.2 val,c4,french,python 5 > k_q06_x2.log
g q06 text dclm,arc,docs_en,rust 5 > k_q06_new.log
