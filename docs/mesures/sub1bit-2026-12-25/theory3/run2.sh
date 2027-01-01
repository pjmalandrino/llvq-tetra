PY=/private/tmp/claude-501/s/968707556597/scratchpad/sub1bit-venv/bin/python; cd ~/llvq-sub1bit-runs/theory3
g() { nice -n 10 $PY s3.py "$@" 2>&1 | grep -vi "loading\|fetching"; }
g q06 text,noise0,noise:1,noise:3,noise:9,t:0.25,t:0.5 val,python 4 > k_q06_x3.log
g q17 text val,dclm,arc,docs_en,rust 5 > k_q17_new.log
g smol rk:0.1 val,python 4 > k_smol_x5.log
g q06 rk:0.1 val,python 4 > k_q06_x5.log
g q17 rk:0.1 val,python 4 > k_q17_x5.log
