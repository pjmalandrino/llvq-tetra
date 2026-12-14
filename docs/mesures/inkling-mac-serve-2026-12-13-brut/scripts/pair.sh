#!/bin/zsh
# base then k2 (shared A/B), back to back, each load-gated
/private/tmp/claude-501/s/606012945781/scratchpad/mac1213/steady.sh /private/tmp/claude-501/s/606012945781/scratchpad/mac1213/bin-base2 base-$1 || exit 3
/private/tmp/claude-501/s/606012945781/scratchpad/mac1213/steady.sh /private/tmp/claude-501/s/606012945781/scratchpad/mac1213/bin-k2 k2-$1 --ab shared
