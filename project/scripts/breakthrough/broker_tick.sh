#!/bin/bash
# One broker pass over $BT/queue (runs on Perlmutter: scrontab, or a login node via pm).
#  1. submitted/*.req whose job left squeue -> done/ with sacct State/ExitCode/Elapsed.
#  2. pending/*.req in name order (prio, then epoch): reject bad requests, submit while
#     the qos has room. gpu_debug: MaxJobsPU=2 / MaxSubmitPU=5, so keep <= DEBUG_MAX
#     (default 3) of our jobs queued there. gpu_regular: keep <= REG_MAX (default 4) queued.
#  3. Write queue/STATUS.txt (squeue snapshot + last actions) for lanes to read.
# Only this script calls sbatch for the breakthrough hunt.
set -uo pipefail
BT=${BT:-/pscratch/sd/r/rmf253/moe-exp/bt}
Q=$BT/queue
LOG=$BT/broker/tick.log
DEBUG_MAX=${DEBUG_MAX:-3}
REG_MAX=${REG_MAX:-7}
ACCOUNT=${ACCOUNT:-m4999_g}
mkdir -p "$Q"/{pending,submitted,done,rejected} "$BT/broker"

LOCK=$BT/broker/tick.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  if [[ -n $(find "$LOCK" -maxdepth 0 -mmin +10 2>/dev/null) ]]; then
    rm -rf "$LOCK"; mkdir "$LOCK" || exit 0
  else
    exit 0
  fi
fi
trap 'rm -rf "$LOCK"' EXIT

log() { echo "$(date -Is) $*" >> "$LOG"; ACTIONS+=("$*"); }
ACTIONS=()

field() { sed -n "s/^$2=//p" "$1" | tail -1; }

# --- 1. retire finished jobs -------------------------------------------------
live=$(squeue -u "$USER" -h -o "%i" 2>/dev/null) || { log "squeue failed; skipping tick"; exit 0; }
for f in "$Q"/submitted/*.req; do
  [[ -e $f ]] || continue
  jid=$(field "$f" JOBID)
  [[ -n $jid ]] || continue
  grep -qx "$jid" <<<"$live" && continue
  IFS='|' read -r state exitc elapsed start end < <(sacct -X -n -P -j "$jid" -o State,ExitCode,Elapsed,Start,End 2>/dev/null | head -1)
  [[ -n ${state:-} ]] || { [[ -n $(find "$f" -mmin +15) ]] || continue; state=UNKNOWN; }
  { echo "STATE=${state%% *}"; echo "EXIT=$exitc"; echo "ELAPSED=$elapsed"; echo "START=$start"; echo "END=$end"; echo "RETIRED=$(date -Is)"; } >> "$f"
  mv "$f" "$Q/done/"
  log "done $(basename "$f") job=$jid state=$state exit=$exitc elapsed=$elapsed"
done

# --- 2. submit pending -------------------------------------------------------
qcount() { squeue -u "$USER" -h -o "%q" 2>/dev/null | grep -c "$1"; }
n_debug=$(qcount debug)
n_reg=$(qcount regular)

reject() { echo "REJECTED=$(date -Is)"$'\n'"REASON=$2" >> "$1"; mv "$1" "$Q/rejected/"; log "reject $(basename "$1"): $2"; }

for f in $(ls "$Q"/pending/*.req 2>/dev/null | sort); do
  name=$(basename "$f")
  unset REG_ID SCRIPT SBATCH_ARGS EXPORTS OUT LANE TAG TIER CAND
  # shellcheck disable=SC1090
  if ! source "$f" 2>/dev/null; then reject "$f" "request does not parse as shell KEY=VALUE"; continue; fi
  [[ ${REG_ID:-} =~ ^BT-[A-Z0-9]+-[0-9]+[A-Za-z0-9.]*$ ]] || { reject "$f" "missing/invalid REG_ID (need BT-<LANE>-<n>)"; continue; }
  [[ ${SCRIPT:-} == /* && -f ${SCRIPT:-} ]] || { reject "$f" "SCRIPT not an existing absolute path: ${SCRIPT:-}"; continue; }
  [[ -n ${SBATCH_ARGS:-} ]] || { reject "$f" "SBATCH_ARGS missing"; continue; }
  if ! eval "sargs=($SBATCH_ARGS)" 2>/dev/null; then reject "$f" "SBATCH_ARGS does not parse"; continue; fi
  envs=()
  if [[ -n ${EXPORTS:-} ]] && ! eval "envs=($EXPORTS)" 2>/dev/null; then reject "$f" "EXPORTS does not parse"; continue; fi

  qos=regular
  if [[ " $SBATCH_ARGS " =~ (-q|--qos)[=\ ]+(gpu_)?debug[\ ] ]]; then qos=debug
  elif [[ ! " $SBATCH_ARGS " =~ (-q|--qos)[=\ ] ]] && grep -Eq '^#SBATCH +(-q|--qos)[= ]+(gpu_)?debug' "$SCRIPT"; then qos=debug
  fi
  if [[ $qos == debug ]]; then (( n_debug < DEBUG_MAX )) || continue
  else (( n_reg < REG_MAX )) || continue
  fi

  lane=${LANE:-x} tag=${TAG:-x}
  out=${OUT:-$BT/$lane/out/${tag}-%j.out}
  mkdir -p "$(dirname "$out")"
  sub=$(cd "$(dirname "$SCRIPT")" && env "${envs[@]}" BT_REG_ID="$REG_ID" BT_REQ="$name" \
        sbatch --parsable -A "$ACCOUNT" -C "${BT_CONSTRAINT:-gpu&hbm40g}" -J "bt-${lane}-${tag}" --comment="$REG_ID" -o "$out" \
        "${sargs[@]}" --export=ALL "$SCRIPT" 2>&1)
  rc=$?
  jid=$(tail -1 <<<"$sub" | cut -d';' -f1)
  if (( rc != 0 )) || [[ ! $jid =~ ^[0-9]+$ ]]; then
    tries=$(( $(grep -c '^SUBMIT_FAIL=' "$f") + 1 ))
    printf 'SUBMIT_FAIL=%q\n' "$(date -Is) $(tr '\n' ' ' <<<"$sub")" >> "$f"
    if grep -Eq 'QOSMax|AssocMax|Socket timed out|Unable to contact' <<<"$sub"; then
      log "deferred $name (qos/slurm busy): $(tail -1 <<<"$sub")"; continue
    fi
    if (( tries >= 3 )); then reject "$f" "sbatch failed 3x: $(tail -1 <<<"$sub")"; else log "sbatch failed ($tries) $name: $(tail -1 <<<"$sub")"; fi
    continue
  fi
  { echo "JOBID=$jid"; echo "QOS=$qos"; echo "OUTFILE=${out//%j/$jid}"; echo "SUBMITTED=$(date -Is)"; } >> "$f"
  mv "$f" "$Q/submitted/"
  log "submit $name job=$jid qos=$qos reg=$REG_ID"
  if [[ $qos == debug ]]; then n_debug=$((n_debug + 1)); else n_reg=$((n_reg + 1)); fi
done

# --- 3. status ---------------------------------------------------------------
{
  echo "broker tick $(date -Is) (debug in-queue ${n_debug}/${DEBUG_MAX}, regular ${n_reg}/${REG_MAX})"
  echo "pending:   $(ls "$Q"/pending/*.req 2>/dev/null | xargs -n1 basename 2>/dev/null | tr '\n' ' ')"
  echo "submitted: $(ls "$Q"/submitted/*.req 2>/dev/null | xargs -n1 basename 2>/dev/null | tr '\n' ' ')"
  for a in "${ACTIONS[@]}"; do echo "  $a"; done
  echo
  squeue -u "$USER" -o "%.10i %.11q %.24j %.2t %.10M %.10l %.5D %R" 2>/dev/null
} > "$Q/STATUS.txt.tmp" && mv "$Q/STATUS.txt.tmp" "$Q/STATUS.txt"
exit 0
