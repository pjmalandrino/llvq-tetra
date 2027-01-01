#!/bin/bash
# logdiff.sh <a.log> <b.log>: the two block-stage logs with times, progress bars and fetch lines removed, diffed.
strip() { grep -v "Fetching\|^twin:\|twin: every" "$1" | sed -E 's/^\[ *[0-9.]+\] //; s/\| [0-9.]+ s//g; s/[0-9.]+ s so far//g; s/[0-9.]+ s a step//g; s/, [0-9.]+ s$//; s/peak RSS [0-9.]+ GB//; s/[0-9.]+ s,/ s,/g; s/ [0-9.]+ s\b//g; s/clock \{[^}]*\}/clock/; s/GPU [0-9.]+ GB/GPU/; s/elapsed [0-9.]+/elapsed/g'; }
diff <(strip "$1") <(strip "$2")
