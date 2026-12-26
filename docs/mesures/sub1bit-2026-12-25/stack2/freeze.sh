cd ~/llvq-sub1bit-runs/stack2; echo "$(date '+%F %T') $(wc -c < PREDICT.md | tr -d ' ') $(shasum -a 256 PREDICT.md | cut -d' ' -f1)" >> predict.sha256; tail -1 predict.sha256
