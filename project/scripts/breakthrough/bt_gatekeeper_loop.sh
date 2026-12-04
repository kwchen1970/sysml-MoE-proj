#!/bin/bash
# Mac-side loop for tmux session bt-broker: every INTERVAL s check the cert, make sure the
# Perlmutter scrontab tick is alive (run one tick via pm if STATUS.txt is stale), and gate
# finished requests. Log: ~/.cache/bt-gatekeeper.log
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PM=/Users/ryanfujii/CS5470/worktrees/bt-base/project/scripts/breakthrough/pm
INTERVAL=${INTERVAL:-120}
LOG=$HOME/.cache/bt-gatekeeper.log
while true; do
  {
    echo "=== $(date '+%F %T') $("$PM" --ttl)"
    age=$("$PM" 'echo $(( $(date +%s) - $(stat -c %Y /pscratch/sd/r/rmf253/moe-exp/bt/queue/STATUS.txt) ))' 2>/dev/null)
    if [[ -z $age ]]; then echo "PM_FAIL ssh to Perlmutter failed"
    elif (( age > 300 )); then echo "STALE_TICK ${age}s; running tick via pm"; "$PM" /pscratch/sd/r/rmf253/moe-exp/bt/bin/broker_tick.sh 2>/dev/null
    fi
    python3 "$HERE/../../analysis/ab_tool/bt_gatekeeper.py" 2>&1
  } >> "$LOG"
  sleep "$INTERVAL"
done
