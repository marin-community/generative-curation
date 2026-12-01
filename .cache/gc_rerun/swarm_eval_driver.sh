#!/bin/zsh
# Follow-up swarm eval waves (MMLU + BPB) for the c075 corpora as swarm runs finish.
# Event-driven on Iris state (controller DB, free): GCS is read (manifest build + export spot-check) only when a
# corpus has >= MIN_BATCH newly succeeded swarm runs beyond those already in a wave manifest, or its swarm is complete.
# A run is never queued twice: new manifests drop every run_name already listed in an earlier wave's manifest.
# Exits once every corpus has all K runs in some wave. Usage: swarm_eval_driver.sh
set -u
cd /Users/michaelryan/Documents/School/Stanford/Research/marin
export IRIS_REVISION_DATE=$(date -u +%F)
K=363; MIN_BATCH=40; INTERVAL=1800
M=experiments/core_eval_manifests
CORPORA=(gc_cascade_c075_10k gc_llm_c075_10k resiliparse_c075_10k)
typeset -A SHORT REGIONS EXTRA
SHORT=(gc_cascade_c075_10k gc-cascade-c075 gc_llm_c075_10k gc-llm-c075 resiliparse_c075_10k rslp-c075)
REGIONS=(gc_cascade_c075_10k "us-central1 us-east5 us-east1" gc_llm_c075_10k "us-central1 us-east5 us-east1" resiliparse_c075_10k "us-central2")
EXTRA=(gc_cascade_c075_10k "" gc_llm_c075_10k "" resiliparse_c075_10k "--children-non-preemptible")
log() { echo "$(date -u "+%m-%d %H:%M:%SZ") $*"; }
count() { timeout 150 uv run --no-sync iris --cluster marin query "$1" 2>/dev/null | awk 'NR>1 && $1 ~ /^[0-9]+$/ {print $1}' | tail -1; }
covered_runs() { tail -q -n +2 $M/olmix_swarm_$1_w*.txt 2>/dev/null | cut -d, -f1 | sort -u; }

launch_wave() {  # corpus
  local c=$1 w full new rows chk rargs=()
  w=$(( $(ls $M/olmix_swarm_${c}_w*.txt 2>/dev/null | wc -l) + 1 ))
  full=$M/olmix_swarm_${c}_all.tmp; new=$M/olmix_swarm_${c}_w$w.txt
  for r in ${=REGIONS[$c]}; do rargs+=(--region $r); done
  timeout 900 uv run --no-sync python -m experiments.data_mixing.build_olmix_bpb_manifest --corpus $c "${rargs[@]}" \
    --out $full >/dev/null 2>&1 || { log "$c: manifest build FAILED"; rm -f $full; return 1; }
  { head -1 $full; tail -n +2 $full | grep -vF -f <(covered_runs $c | sed 's/$/,/'); } > $new
  rm -f $full
  rows=$(( $(wc -l < $new) - 1 ))
  (( rows > 0 )) || { log "$c: no new results JSONs yet"; rm -f $new; return 1; }
  chk=$(timeout 900 uv run --no-sync python .cache/fineweb_repro/verify_swarm_exports.py $new 512 3 2>/dev/null)
  [[ -n "$chk" && -z $(echo "$chk" | grep -v " FULL ") ]] || { log "$c: export spot-check not all FULL; w$w NOT launched"; echo "$chk"; rm -f $new; return 1; }
  log "$c: w$w with $rows new runs"
  zsh .cache/gc_rerun/swarm_eval_submit.sh ${SHORT[$c]} $new $w ${=EXTRA[$c]} || { log "$c: SUBMIT FAILED w$w (manifest kept; resubmit by hand)"; return 1; }
}

log "driver start"
while true; do
  finished=0
  for c in $CORPORA; do
    cov=$(covered_runs $c | wc -l | tr -d ' ')
    (( cov >= K )) && { (( finished++ )); continue; }
    done_runs=$(count "SELECT count(DISTINCT substr(job_id, instr(job_id, '/olmix-$c-'))) FROM jobs WHERE job_id LIKE '/michaelryan/olmix-coord-$c-%' AND depth=2 AND state=4")
    [[ -z "$done_runs" ]] && { log "controller unreachable; retrying"; continue; }
    if (( done_runs - cov >= MIN_BATCH || (done_runs >= K && done_runs > cov) )); then
      log "$c: $done_runs runs done, $cov covered"
      launch_wave $c
    fi
  done
  (( finished == ${#CORPORA} )) && { log "all corpora: $K/$K swarm runs in eval waves"; exit 0; }
  sleep $INTERVAL
done
