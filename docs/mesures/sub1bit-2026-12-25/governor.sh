#!/bin/bash
# governor.sh: keep the machine usable. Every 30 s: if the 1-minute load is above HI, or macOS reports a CPU speed
# limit under 100, pause (SIGSTOP) the YOUNGEST running sub1bit job; if the load is under LO, resume (SIGCONT) the
# OLDEST paused one. One action a cycle, then 90 s of rest because the load average lags. Logs to lanes.log.
HI=${HI:-12}; LO=${LO:-8}; R=$HOME/llvq-sub1bit-runs
echo $$ > $R/governor.pid
jobs_by_age() {  # prints "<seconds> <pid> <stat>" for every sub1bit python process
  ps -Ao pid,stat,etime,command | awk '$4 ~ /sub1bit-venv\/bin\/python$/ && $0 !~ /--device mps/ {
    n = split($3, a, /[-:]/); s = 0
    if (n == 2) s = a[1]*60 + a[2]; else if (n == 3) s = a[1]*3600 + a[2]*60 + a[3]; else if (n == 4) s = a[1]*86400 + a[2]*3600 + a[3]*60 + a[4]
    print s, $1, $2 }'
}
while :; do
  load=$(sysctl -n vm.loadavg | awk '{print $2}')
  limit=$(pmset -g therm 2>/dev/null | awk -F= '/CPU_Speed_Limit/{gsub(/ /,"",$2); print $2}'); limit=${limit:-100}
  all=$(jobs_by_age)
  # never pause a job whose command line matches a line of governor.protect (the campaign's priority runs)
  if [ -s $R/governor.protect ]; then
    prot=$(ps -Ao pid,command | grep -F -f $R/governor.protect | awk '{print $1}' | tr '\n' ' ')
    all=$(echo "$all" | awk -v p=" $prot" '{ if (index(p, " " $2 " ") == 0 || $3 ~ /T/) print }')
  fi
  run=$(echo "$all" | awk '$3 !~ /T/' | sort -n | head -1 | awk '{print $2}')
  nrun=$(echo "$all" | awk '$3 !~ /T/ && NF' | wc -l | tr -d ' ')
  stp=$(echo "$all" | awk '$3 ~ /T/' | sort -rn | head -1 | awk '{print $2}')
  if awk "BEGIN{exit !($load > $HI || $limit < 100)}" && [ -n "$run" ] && [ "$nrun" -gt 2 ]; then
    kill -STOP $run && echo "$(date '+%T') governor: paused $run (load $load, speed limit $limit, $nrun running)" >> $R/lanes.log; sleep 90
  elif awk "BEGIN{exit !($load < $LO && $limit >= 100)}" && [ -n "$stp" ]; then
    kill -CONT $stp && echo "$(date '+%T') governor: resumed $stp (load $load)" >> $R/lanes.log; sleep 90
  else sleep 30; fi
done
