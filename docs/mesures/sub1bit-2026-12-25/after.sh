#!/bin/bash
# after.sh <pid> <command...>: wait for a process to end, then run the command. A NEW file: never edit a running launcher.
p=$1; shift
while kill -0 "$p" 2>/dev/null; do sleep 30; done
exec "$@"
