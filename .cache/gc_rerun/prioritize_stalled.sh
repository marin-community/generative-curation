#!/bin/zsh
# Move c075 mix-arm cells that are live at BATCH but have no running task (preempted, waiting for capacity) to INTERACTIVE,
# pinned to the region with their furthest checkpoint (user-approved 11-23 for the Nov 25 target).
# Usage: prioritize_stalled.sh [--go]     (without --go: print the plan only)
# Per cell: furthest checkpoint among the arm regions (fsutil/ADC; refuses if a GCS listing fails); cancels the stalled
# cell job (its coordinator keeps running its other cells), then one coordinator per (arm, region):
# <base>-r<N><c1|e5|c2> running launch_10k_natural --only <cells> --allowed-regions <region> --child-priority interactive.
set -u
cd /Users/michaelryan/Documents/School/Stanford/Research/marin
set -a; source .env; set +a
export IRIS_REVISION_DATE=$(date -u +%F)
IRIS=(uv run --no-sync iris --cluster marin)
EXC=(--exclude '^\.cache/' --exclude '^experiments/scaling_law_sweeps/dclm_core/custom_tasks/' --exclude '^vendor/evalchemy/' --exclude '^docs/' --exclude '^mixtrends\.html$' --exclude '^scripts/ray_multihost_vllm/' --exclude '^experiments/baseline_collection/[^/]*\.html$' --exclude '^tests/')
GO=${1:-}
log() { echo "$(date -u "+%m-%d %H:%M:%SZ") $*"; }
q() { timeout 300 "${IRIS[@]}" query "$1" 2>/dev/null | grep '^/michaelryan'; }

for r in us-central1 us-east5 us-central2; do
  timeout 120 uv run --no-sync fsutil ls "gs://marin-$r/metadata/" >/dev/null 2>&1 || { log "GCS listing failed in $r; refusing to guess checkpoint regions"; exit 1; }
done

stalled=(${(f)"$(q "SELECT j.job_id FROM jobs j WHERE j.job_id LIKE '/michaelryan/10k-natural-%c075-10k-mix-%-b%/%' AND j.depth=2 AND j.state IN (1,2,3,9) AND NOT EXISTS (SELECT 1 FROM tasks t WHERE t.job_id=j.job_id AND (t.state=3 OR t.priority_band<3))")"})
stalled=(${stalled%% *})
(( ${#stalled} )) || { log "no stalled batch cells"; exit 0; }
log "${#stalled} stalled batch cell(s)"

typeset -A REGION ARM
for j in $stalled; do
  cell=${j##*/}
  run=${cell#curation-}
  case $run in
    curation-gc_cascade_c075_10k_*) DS=gc_cascade_c075_10k; S=gc-cascade-c075; AR=(us-central1 us-east5) ;;
    curation-gc_llm_c075_10k_*) DS=gc_llm_c075_10k; S=gc-llm-c075; AR=(us-central1 us-east5) ;;
    curation-resiliparse_c075_10k_*) DS=resiliparse_c075_10k; S=resiliparse-c075; AR=(us-central2) ;;
  esac
  [[ $run == *_mix_mmlu_* ]] && A=mmlu || A=olmixexact
  best=${AR[1]}; bstep=-1; steps=""
  for r in $AR; do
    m=0
    for base in "gs://marin-$r/tmp/ttl=14d/checkpoints-temp/marin-$r/checkpoints/isoflop-curation/$run/checkpoints/" "gs://marin-$r/checkpoints/isoflop-curation/$run/checkpoints/"; do
      s=$(timeout 120 uv run --no-sync fsutil ls "$base" 2>/dev/null | grep -oE 'step-[0-9]+' | sed 's/step-//' | sort -n | tail -1)
      [[ -n $s ]] && (( s > m )) && m=$s
    done
    steps+="$r=$m "
    (( m > bstep )) && { bstep=$m; best=$r; }
  done
  REGION[$j]=$best; ARM[$j]="$DS $S $A"
  log "plan: ${run#curation-${DS}_mix_} -> $best ($steps)"
done
[[ $GO == --go ]] || { log "dry run; pass --go to cancel and relaunch ${#REGION} cell(s) at interactive"; exit 0; }

printf '%s\n' ${(k)REGION} | timeout 300 "${IRIS[@]}" job cancel --exact --stdin 2>&1 | grep -cE '^\s+/michaelryan' | xargs -I{} echo "$(date -u "+%m-%d %H:%M:%SZ") cancelled {} stalled cell job(s)"
typeset -A SHORT; SHORT=(us-central1 c1 us-east5 e5 us-central2 c2)
for key in ${(u)${(v)ARM}}; do
  DS=${key%% *}; S=${${key#* }% *}; A=${key##* }
  BASE=/michaelryan/10k-natural-$S-10k-mix-$A-b
  if [[ $A == mmlu ]]; then
    M=(${DS}_mix_mmlu_stem_clp_r100k20_lambda0p05 ${DS}_mix_mmlu_humanities_clp_r100k20_lambda0p05 ${DS}_mix_mmlu_social_sciences_clp_r100k20_lambda0p05); W=(512 1536); B=3e20
  else
    M=(${DS}_mix_olmixexact_lambda0p01); W=(512 1536 2432); B=9e20
  fi
  n=$(q "SELECT job_id FROM jobs WHERE job_id LIKE '$BASE-r%' AND depth=1" | sed -E 's|.*-b-r([0-9]+).*|\1|' | sort -n | tail -1)
  n=$(( ${n:-0} + 1 ))
  for r in us-central1 us-east5 us-central2; do
    only=()
    for j in ${(k)REGION}; do [[ ${ARM[$j]} == $key && ${REGION[$j]} == $r ]] && only+=(${${${j##*/}#curation-curation-}#${DS}_mix_}); done
    (( ${#only} )) || continue
    name=${BASE#/michaelryan/}-r$n${SHORT[$r]}
    out=$("${IRIS[@]}" job run "${EXC[@]}" --region us-central2 --no-preemptible --priority batch --cpu 4 --memory 2GB --no-wait \
      --job-name $name -e WANDB_API_KEY "$WANDB_API_KEY" -e HF_TOKEN "$HF_TOKEN" -- \
      python experiments/scaling_law_sweeps/launch_10k_natural.py --methods $M --widths $W --max-budget $B \
      --allowed-regions $r --child-priority interactive --only $only 2>&1 | grep -oE 'Job submitted: [^ ]*|rror.*' | tail -1)
    log "PRIORITIZE (user 11-23 'allowed to move'): $S $A $r: ${#only} cell(s) [${only}] -> $out"
  done
done
