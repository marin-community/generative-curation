#!/bin/zsh
# Eval waves for one c075 corpus's mix arms as their cells finish (adapted from .cache/fineweb_repro/mix_eval_driver.sh):
#   general (olmixexact, 25 cells) -> 60-task OLMo BPB;  mmlu (3 domain arms, 54 cells) -> mmlu_sl_verb 5-shot.
# Event-driven on Iris state (controller DB). A group's next wave launches as soon as >= MIN_BATCH new cells are done;
# waves may overlap (11-20: get finished cells evaluated sooner). Run names already submitted are tracked in
# mix_eval_submitted_<corpus>_<group>.txt and never re-queued. Each wave splits by region; us-central2 children go
# --children-non-preemptible (reserved v4 pool). Everything at BATCH priority (user 11-19).
# Usage: mix_eval_driver.sh <gc_cascade_c075_10k|gc_llm_c075_10k|resiliparse_c075_10k> [first_wave_number]
set -u
cd /Users/michaelryan/Documents/School/Stanford/Research/marin
set -a; source .env; set +a
export IRIS_REVISION_DATE=$(date -u +%F)  # local iris is past the controller's 14-day root-submit window
IRIS=(uv run --no-sync iris --cluster marin)
EXCL=(--exclude '^\.cache/' --exclude '^experiments/scaling_law_sweeps/dclm_core/custom_tasks/' --exclude '^vendor/evalchemy/' --exclude '^docs/' --exclude '^mixtrends\.html$' --exclude '^scripts/ray_multihost_vllm/' --exclude '^experiments/baseline_collection/[^/]*\.html$' --exclude '^tests/')
TASKS=$(cat .cache/dclm_repro/bpb60_tasks.txt)
D=.cache/gc_rerun
DS=$1
typeset -A SHORTS ARMREGS
SHORTS=(gc_cascade_c075_10k gc-cascade-c075 gc_llm_c075_10k gc-llm-c075 resiliparse_c075_10k resiliparse-c075)
ARMREGS=(gc_cascade_c075_10k "us-central1 us-east5 us-central2" gc_llm_c075_10k "us-central1 us-east5 us-central2" resiliparse_c075_10k "us-central2")
SHORT=${SHORTS[$DS]}; REGIONS=(${=ARMREGS[$DS]})
MIN_BATCH=1; INTERVAL=900
GROUPS_=(general mmlu)
typeset -A COORD CELLS PREFIX METHODS COVERED
COORD=(general /michaelryan/10k-natural-$SHORT-10k-mix-olmixexact-b mmlu /michaelryan/10k-natural-$SHORT-10k-mix-mmlu-b)
CELLS=(general 25 mmlu 54)
PREFIX=(general olmix-bpb-$SHORT-mix mmlu mmlu-models-$SHORT)
METHODS=(general "--method ${DS}_mix_olmixexact_lambda0p01"
         mmlu "--method ${DS}_mix_mmlu_stem_clp_r100k20_lambda0p05 --method ${DS}_mix_mmlu_humanities_clp_r100k20_lambda0p05 --method ${DS}_mix_mmlu_social_sciences_clp_r100k20_lambda0p05")
WAVE=${2:-1}; COVERED=(general 0 mmlu 0)
# Iris prunes week-old finished jobs, so a count of ALL finished cells shrinks over time and hides new finishes (11-26:
# GCC 1B hum was missed). Count only cells finished in the last 2 days: monotonic for the driver's lifetime. On start,
# COVERED=0 so the first round rebuilds the manifest and launches anything finished but never submitted.
SINCE_MS=$(( ($(date +%s) - 2 * 86400) * 1000 ))
for g in $GROUPS_; do touch $D/mix_eval_submitted_${DS}_$g.txt; done
log() { echo "$(date -u +%H:%M:%SZ) $*"; }
count() { "${IRIS[@]}" query "$1" 2>/dev/null | grep -oE '^\s*[0-9]+\s*$' | tr -d ' ' | tail -1; }

submit() {  # group manifest region -> job id
  local g=$1 f=$2 r=$3 name
  local -a np cmd
  name=${PREFIX[$g]}-w${WAVE}-${r}
  [[ $r == us-central2 ]] && np=(--children-non-preemptible)
  if [[ $g == general ]]; then
    cmd=(python -m experiments.scaling_law_sweeps.olmo_bpb.launch_olmo_bpb_manifest --manifest $f --launch --tasks "$TASKS")
  else
    cmd=(python -m experiments.data_mixing.launch_mmlu_models --manifest $f --launch)
  fi
  "${IRIS[@]}" job run --no-wait --region us-central2 --cpu 2 --memory 4GB --enable-extra-resources --no-preemptible \
    --priority batch --job-name $name -e HF_TOKEN "$HF_TOKEN" -e WANDB_API_KEY "$WANDB_API_KEY" "${EXCL[@]}" \
    -- "${cmd[@]}" --child-priority batch $np --keepalive-timeout 172800 2>&1 | sed -n 's|.*Job submitted: \(/michaelryan/[^ ]*\).*|\1|p' | tail -1
}

launch_wave() {  # group -> 0 if at least one wave job was launched
  local g=$1 all=$D/mix_eval_all_${DS}_$1.csv new=$D/mix_eval_new_${DS}_$1.csv rows full launched=1 r f jid
  timeout 1800 uv run --no-sync python -m experiments.scaling_law_sweeps.olmo_bpb.build_curation_bpb_manifest ${=METHODS[$g]} \
    --out $all >/dev/null 2>&1 || { log "$g: manifest build FAILED"; return 2; }
  { head -1 $all; tail -n +2 $all | grep -v -F -f $D/mix_eval_submitted_${DS}_$g.txt; } > $new
  rows=$(( $(wc -l < $new) - 1 ))
  (( rows > 0 )) || { log "$g: nothing new to evaluate"; return 1; }
  full=$(timeout 1800 uv run --no-sync python .cache/fineweb_repro/verify_manifest_exports.py $new 2>/dev/null | grep -c " FULL ")
  (( full == rows )) || { log "$g: only $full of $rows exports FULL; wave w$WAVE NOT launched (check $new)"; return 2; }
  for r in $REGIONS; do
    grep -q ",$r," $new || continue
    f=experiments/core_eval_manifests/${PREFIX[$g]//-/_}_w${WAVE}_${r//-/}.txt
    { head -1 $new; grep ",$r," $new; } > $f
    jid=$(submit $g $f $r)
    [[ -n "$jid" ]] || { log "$g: SUBMIT FAILED for $f"; continue; }
    tail -n +2 $f | cut -d, -f1 | sed 's/$/,/' >> $D/mix_eval_submitted_${DS}_$g.txt
    log "$g: launched $jid ($(( $(wc -l < $f) - 1 )) cells, $r)"; launched=0
  done
  return $launched
}

log "driver start $DS: wave w$WAVE, covered general=${COVERED[general]} mmlu=${COVERED[mmlu]}"
while true; do
  finished=0
  for g in $GROUPS_; do
    done_cells=$(count "SELECT count(DISTINCT substr(job_id, instr(job_id,'curation-curation'))) FROM jobs WHERE job_id LIKE '${COORD[$g]}%/%' AND depth=2 AND state=4 AND finished_at_ms > $SINCE_MS")
    inflight=$(count "SELECT count(*) FROM jobs WHERE job_id LIKE '/michaelryan/${PREFIX[$g]}-w%' AND depth=1 AND state IN (1,2,3,9)")
    [[ -z "$done_cells" || -z "$inflight" ]] && { log "controller unreachable; retrying"; continue; }
    (( COVERED[$g] >= CELLS[$g] && inflight == 0 )) && { (( finished++ )); continue; }
    new=$(( done_cells - COVERED[$g] ))
    if (( new >= MIN_BATCH )); then
      log "$g: $done_cells cells done ($new new)"
      # rc 0 = launched, 1 = nothing new, 2 = not ready (retry next round without advancing COVERED)
      launch_wave $g; rc=$?
      (( rc == 0 )) && (( WAVE++ ))
      (( rc != 2 )) && COVERED[$g]=$done_cells
    fi
  done
  (( finished == ${#GROUPS_} )) && { log "all mix-arm cells submitted for eval and no wave in flight"; exit 0; }
  sleep $INTERVAL
done
