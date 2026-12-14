#!/bin/zsh
# Mac identity gates of this worktree: xident, the twins, inkrun digest, inkspec ident.
# usage: gates.sh <label>   ; builds and copies the binaries out first, then one guard hold.
set -u
L=$1
S=/private/tmp/claude-501/s/606012945781/scratchpad/mac1213
W=/Users/pjmalandrino/Documents/Pro/workspace/poc/llvq/.claude/worktrees/inkling-mac-1213
export CARGO_TARGET_DIR=/private/tmp/claude-501/s/606012945781/scratchpad/target-mac
cd $W
O=$S/gates-$L
B=$S/bin-$L
mkdir -p $O $B
M=$HOME/.llvq/models/sha256-1e9314dba89332cb1af444619dc5d31a2a1ed6a50a1112e0ca2b8fc55bb6bfd3
C=$W/docs/mesures/inkling-mac-prefix-2026-11-26-brut/long.json
$S/buildcopy.sh $B -p llvq-runtime --features metal --bin inkverify --bin inkspec --bin llvq > $O/build.log 2>&1 || { echo build-rt failed; exit 1; }
$S/buildcopy.sh $B -p llvq-llm --features metal --bin inkrun >> $O/build.log 2>&1 || { echo build-inkrun failed; exit 1; }
RAYON_NUM_THREADS=4 nice -n 15 cargo test -j 4 --release -p llvq-llm --features metal --no-run --test inkling_attn_dense --test inkling_attn_scores --test inkling_glue --test inkling_decode_kernels --message-format=json 2>>$O/build.log | python3 -c "
import sys,json,shutil,os
for l in sys.stdin:
    try: m=json.loads(l)
    except Exception: continue
    if m.get('reason')=='compiler-artifact' and m.get('executable') and m['target']['kind']==['test']:
        shutil.copy2(m['executable'], os.path.join(sys.argv[1], 'test-'+m['target']['name'])); print('copied', m['target']['name'])
" $B >> $O/build.log
grep -E "^error" $O/build.log && { echo build errors; exit 1; }
ls $B | grep -c test- | read n; [ "$n" = 4 ] || { echo "test binaries: $n of 4"; exit 1; }
(date; uptime; memory_pressure -Q | tail -1; git rev-parse HEAD; git status --short | grep -v '^??' | head) > $O/gates.machine
cat > $O/run.sh <<EOS
#!/bin/zsh
cd $W
$B/inkverify xident --level 2 --rows-kernels on --wide-rows on --moe-r2 on --model $M/inkling.json --context $C --out $O/xident.json --ctxs 0:500,0:8190 --rows 2,4,8 2> $O/xident.log
echo "xident rc=\$? \$(tail -1 $O/xident.log)"
for t in inkling_attn_dense inkling_attn_scores inkling_glue inkling_decode_kernels; do
  $B/test-\$t > $O/twins-\$t.log 2>&1
  echo "\$t rc=\$? \$(grep 'test result' $O/twins-\$t.log)"
done
$B/inkrun --config $M/config.json --checkpoint $M/model.safetensors --layers $M/layers --device metal \
  --require-layers 24 --glue fused --attn fused+scores --head int4 --head-table $M/tables/unembed.q4g64.llvqraw \
  --embed-tables $M/tables --kv-window bounded=1024 --attn-chunk 128 --prefill-chunk 512 \
  --tokens $HOME/llvq-inkling-mini/lot4-coord/tokens.json --n 257 \
  --alternate none,flip_gu_dev+flip_gu_r2+flip_down_r2+flip_top8_par+flip_attn_r2+flip_glue_unroll+flip_scores_unroll --alt-block 4 \
  --out $O/ab257.json --logits-out $O/ab257.logits.f32 > $O/ab257.log 2>&1
echo "inkrun rc=\$? sha \$(shasum -a 256 $O/ab257.logits.f32 | cut -c1-16) want acc472f20aea922d"
rm -f $O/ab257.logits.f32
$B/inkspec ident --model $M/inkling.json --mtp $HOME/llvq-inkling-mini/mtp-ed40e7da/mtp.safetensors --mtp-config $HOME/llvq-inkling-mini/native/config.json \
  --level 2 --verify exact --rows-kernels on --wide-rows on --moe-r2 on --dtype f16 --tau 0.3 --kmax 7 \
  --prompts ops/data/spec-prompts-recopie-v1.jsonl --kinds code,math,chat --per-kind 1 --max-new 64 --k 3,auto \
  --spec-draft head,copy,copy+head,copy-follow,copy-follow+head --out $O/ident.json 2> $O/ident.log
echo "inkspec ident rc=\$? same-true \$(grep -c 'same true' $O/ident.log) same-false \$(grep -c 'same false' $O/ident.log)"
date
EOS
chmod +x $O/run.sh
memory_pressure -Q | tail -1
LLVQ_THREADS=12 $HOME/.llvq-guard/heavy.sh "inkling-mac-1213: Mac identity gates $L" $O/run.sh 2>&1 | tee $O/summary.txt
