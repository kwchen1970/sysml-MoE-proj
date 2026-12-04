#!/bin/bash
# Lane-side: drop one sbatch request into the breakthrough broker queue (runs on Perlmutter).
#
#   bt_enqueue.sh PRIO LANE TAG KEY=VALUE...      build the request from arguments
#   bt_enqueue.sh -f /path/to/file.req PRIO LANE TAG   copy a prepared KEY=VALUE file
#
# PRIO: 0=T2/confirm 1=T0 smoke 2=T1 screen 3=profiling/A-A.
# Required keys: REG_ID=BT-<LANE>-<n>, SCRIPT=/abs/path/to/sbatch_script,
#                SBATCH_ARGS='-q debug -N 2 -G 8 -t 00:20:00'.
# Optional keys: EXPORTS='K=V K2="a b"' (exported into the job env at submit time),
#                TIER=T0|T1|T2|T2C|PROF|AA, CAND=<tag>, OUT=/abs/out-%j.out, NOTE=...
# Prints the queued file name. Results land in $BT/queue/done/<name> (JOBID, STATE, OUT).
set -euo pipefail
BT=${BT:-/pscratch/sd/r/rmf253/moe-exp/bt}
Q=$BT/queue
mkdir -p "$Q"/{pending,submitted,done,rejected}

src=""
if [[ ${1:-} == -f ]]; then src=$2; shift 2; fi
(( $# >= 3 )) || { sed -n '2,13p' "$0"; exit 1; }
prio=$1 lane=$2 tag=$3; shift 3
[[ $prio =~ ^[0-9]$ ]] || { echo "PRIO must be one digit" >&2; exit 1; }
[[ $lane =~ ^[a-z0-9]+$ && $tag =~ ^[A-Za-z0-9.+-]+$ ]] || { echo "LANE [a-z0-9]+, TAG [A-Za-z0-9.+-]+" >&2; exit 1; }

name="${prio}_$(date +%s)_${lane}_${tag}.req"
tmp="$Q/pending/.${name}.tmp"
{
  [[ -n $src ]] && cat "$src"
  for kv in "$@"; do
    k=${kv%%=*} v=${kv#*=}
    [[ $k =~ ^[A-Z_][A-Z0-9_]*$ && $kv == *=* ]] || { echo "bad KEY=VALUE: $kv" >&2; rm -f "$tmp"; exit 1; }
    printf '%s=%q\n' "$k" "$v"
  done
  echo "LANE=$lane"
  echo "TAG=$tag"
  echo "ENQUEUED=$(date -Is)"
} > "$tmp"

grep -q '^REG_ID=' "$tmp" || echo "warning: no REG_ID; the broker will reject this request" >&2
mv "$tmp" "$Q/pending/$name"
echo "$name"
