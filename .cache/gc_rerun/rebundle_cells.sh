#!/bin/zsh
# Relaunch the cells of a c075 mix-arm coordinator whose bundle the Iris controller can no longer serve (HTTP 500 on
# /blobs/<cid> for bundles evicted from its in-memory LRU; see memory feedback_iris_bundle_fetch_500_burns_failure_budget).
# Usage: rebundle_cells.sh <coordinator job id> [--go]      (without --go: print the plan only)
# Picks the coordinator's cells that died (state 5/7) or are live with no running task (they need a bundle fetch to start),
# skips cells live or succeeded under a sibling <base>-r* coordinator, finds each cell's furthest checkpoint region among the
# arm regions (fresh cells, no checkpoint anywhere: all arm regions), cancels the live picks, and submits one fresh-bundle coordinator per region:
# <base>-r<N><c1|e5|c2|any> running launch_10k_natural --only <cells> --allowed-regions <region>, all at batch. Running cells are
# never touched. Refuses unless the coordinator's bundle had a fetch failure in the last hour.
set -u
cd /Users/michaelryan/Documents/School/Stanford/Research/marin
set -a; source .env; set +a
export IRIS_REVISION_DATE=$(date -u +%F)
IRIS=(uv run --no-sync iris --cluster marin)
EXC=(--exclude '^\.cache/' --exclude '^experiments/scaling_law_sweeps/dclm_core/custom_tasks/' --exclude '^vendor/evalchemy/' --exclude '^docs/' --exclude '^mixtrends\.html$' --exclude '^scripts/ray_multihost_vllm/' --exclude '^experiments/baseline_collection/[^/]*\.html$' --exclude '^tests/')
COORD=$1; GO=${2:-}
log() { echo "$(date -u "+%m-%d %H:%M:%SZ") $*"; }
q() { timeout 200 "${IRIS[@]}" query "$1" 2>/dev/null | grep '^/michaelryan'; }
num() { timeout 200 "${IRIS[@]}" query "$1" 2>/dev/null | awk 'NR>1 && $1 ~ /^[0-9]+$/ {print $1}' | tail -1; }

BASE=${COORD%-b*}-b
case $BASE in
  *gc-cascade-c075*) DS=gc_cascade_c075_10k; AR=(us-central1 us-east5) ;;
  *gc-llm-c075*) DS=gc_llm_c075_10k; AR=(us-central1 us-east5) ;;
  *resiliparse-c075*) DS=resiliparse_c075_10k; AR=(us-central2) ;;
  *) echo "unknown coordinator $COORD"; exit 2 ;;
esac
case $BASE in
  *-mix-mmlu-b) M=(${DS}_mix_mmlu_stem_clp_r100k20_lambda0p05 ${DS}_mix_mmlu_humanities_clp_r100k20_lambda0p05 ${DS}_mix_mmlu_social_sciences_clp_r100k20_lambda0p05); W=(512 1536); B=3e20 ;;
  *-mix-olmixexact-b) M=(${DS}_mix_olmixexact_lambda0p01); W=(512 1536 2432); B=9e20 ;;
  *) echo "unknown arm $BASE"; exit 2 ;;
esac

bundle=$(q "SELECT job_id, bundle_id FROM job_config WHERE job_id='$COORD'" | awk '{print $2}')
[[ -n $bundle ]] || { log "no bundle for $COORD (controller unreachable?)"; exit 1; }
ff=$(num "SELECT count(*) FROM task_attempts WHERE error LIKE '%Failed to fetch $bundle%' AND started_at_ms > (strftime('%s','now')-3600)*1000")
log "$COORD bundle ${bundle:0:12}: $ff fetch failures in the last hour"
(( ${ff:-0} > 0 )) || { log "bundle is being served; nothing to do"; exit 0; }

dead=(${(f)"$(q "SELECT job_id FROM jobs WHERE job_id LIKE '$COORD/%' AND depth=2 AND state IN (5,7)")"})
stuck=(${(f)"$(q "SELECT j.job_id FROM jobs j WHERE j.job_id LIKE '$COORD/%' AND j.depth=2 AND j.state IN (1,2,3,9) AND NOT EXISTS (SELECT 1 FROM tasks t WHERE t.job_id=j.job_id AND t.state=3)")"})
covered=(${(f)"$(q "SELECT job_id FROM jobs WHERE job_id LIKE '$BASE%/%' AND job_id NOT LIKE '$COORD/%' AND depth=2 AND state IN (1,2,3,4,9)" | sed 's|.*/||')"})

# fsutil (ADC) instead of gcloud: expired gcloud user creds make every listing come back empty, which would read as
# "no checkpoint anywhere" and relaunch resumable cells in the wrong region from step 0. Probe first; refuse on failure.
for r in $AR; do
  timeout 120 uv run --no-sync fsutil ls "gs://marin-$r/metadata/" >/dev/null 2>&1 || { log "GCS listing failed in $r; refusing to guess checkpoint regions"; exit 1; }
done
typeset -A REGION
cancel=()
for j in $dead $stuck; do
  [[ -z $j ]] && continue
  cell=${j##*/}
  (( ${covered[(Ie)$cell]} )) && { log "skip (covered by a sibling coordinator): $cell"; continue; }
  run=${cell#curation-}
  best=any; bstep=0; steps=""
  for r in $AR; do
    m=0
    for base in "gs://marin-$r/tmp/ttl=14d/checkpoints-temp/marin-$r/checkpoints/isoflop-curation/$run/checkpoints/" "gs://marin-$r/checkpoints/isoflop-curation/$run/checkpoints/"; do
      s=$(timeout 120 uv run --no-sync fsutil ls "$base" 2>/dev/null | grep -oE 'step-[0-9]+' | sed 's/step-//' | sort -n | tail -1)
      [[ -n $s ]] && (( s > m )) && m=$s
    done
    steps+="$r=$m "
    (( m > bstep )) && { bstep=$m; best=$r; }
  done
  REGION[$cell]=$best
  (( ${stuck[(Ie)$j]} )) && cancel+=($j)
  log "plan: ${run#curation-${DS}_mix_} -> $best ($steps)$( (( ${stuck[(Ie)$j]} )) && echo ' [cancel live job]')"
done
(( ${#REGION} )) || { log "no cells to relaunch"; exit 0; }
[[ $GO == --go ]] || { log "dry run; pass --go to cancel ${#cancel} live job(s) and relaunch ${#REGION} cell(s)"; exit 0; }

if (( ${#cancel} )); then
  printf '%s\n' $cancel | timeout 300 "${IRIS[@]}" job cancel --exact --stdin 2>&1 | grep -cE '^\s+/michaelryan' | xargs -I{} echo "$(date -u "+%m-%d %H:%M:%SZ") cancelled {} live job(s)"
fi
n=$(q "SELECT job_id FROM jobs WHERE job_id LIKE '$BASE-r%' AND depth=1" | sed -E 's|.*-b-r([0-9]+).*|\1|' | sort -n | tail -1)
n=$(( ${n:-0} + 1 ))
typeset -A SHORT; SHORT=(us-central1 c1 us-east5 e5 us-central2 c2 any any)
for r in $AR any; do
  only=()
  for cell in ${(k)REGION}; do [[ ${REGION[$cell]} == $r ]] && only+=(${${cell#curation-curation-}#${DS}_mix_}); done
  (( ${#only} )) || continue
  name=${BASE#/michaelryan/}-r$n${SHORT[$r]}
  out=$("${IRIS[@]}" job run "${EXC[@]}" --region us-central2 --no-preemptible --priority batch --cpu 4 --memory 2GB --no-wait \
    --job-name $name -e WANDB_API_KEY "$WANDB_API_KEY" -e HF_TOKEN "$HF_TOKEN" -- \
    python experiments/scaling_law_sweeps/launch_10k_natural.py --methods $M --widths $W --max-budget $B \
    --allowed-regions ${=${${r:#any}:-$AR}} --child-priority batch --only $only 2>&1 | grep -oE 'Job submitted: [^ ]*|rror.*' | tail -1)
  log "$r: ${#only} cell(s) -> $out"
done
