#!/bin/zsh
# Relaunch c075 mix-arm cells that are neither succeeded nor live under ANY coordinator of their arm (e.g. children
# killed with "Parent job terminated" when a relaunch coordinator lost its task to the 11-20 controller /blobs fault).
# Usage: relaunch_orphans.sh [--go]     (without --go: print the plan only)
# Per orphan: furthest checkpoint region among the arm regions (fsutil/ADC; refuses if GCS listing fails), then one
# fresh coordinator per (arm, region): <base>-r<N><c1|e5|c2|any> running launch_10k_natural --only <cells>, all at batch.
# launch_10k_natural skips cells that are already done (skip_if_done), so a finished-but-unrecorded cell is not retrained.
set -u
cd /Users/michaelryan/Documents/School/Stanford/Research/marin
set -a; source .env; set +a
export IRIS_REVISION_DATE=$(date -u +%F)
IRIS=(uv run --no-sync iris --cluster marin)
EXC=(--exclude '^\.cache/' --exclude '^experiments/scaling_law_sweeps/dclm_core/custom_tasks/' --exclude '^vendor/evalchemy/' --exclude '^docs/' --exclude '^mixtrends\.html$' --exclude '^scripts/ray_multihost_vllm/' --exclude '^experiments/baseline_collection/[^/]*\.html$' --exclude '^tests/')
GO=${1:-}
log() { echo "$(date -u "+%m-%d %H:%M:%SZ") $*"; }
q() { timeout 300 "${IRIS[@]}" query "$1" 2>/dev/null | grep "$2"; }

for r in us-central1 us-east5 us-central2; do
  timeout 120 uv run --no-sync fsutil ls "gs://marin-$r/metadata/" >/dev/null 2>&1 || { log "GCS listing failed in $r; refusing to guess checkpoint regions"; exit 1; }
done

orphans=(${(f)"$(q "SELECT substr(job_id, instr(job_id,'curation-curation')) FROM jobs WHERE job_id LIKE '/michaelryan/10k-natural-%c075-10k-mix-%-b%/%' AND depth=2 GROUP BY 1 HAVING max(state IN (1,2,3,4,9))=0" '^curation-curation')"})
(( ${#orphans} )) || { log "no orphan cells"; exit 0; }
log "${#orphans} orphan cell(s)"

typeset -A REGION ARM
for cell in $orphans; do
  cell=${cell%% *}
  run=${cell#curation-}
  case $run in
    curation-gc_cascade_c075_10k_*) DS=gc_cascade_c075_10k; S=gc-cascade-c075; AR=(us-central1 us-east5) ;;
    curation-gc_llm_c075_10k_*) DS=gc_llm_c075_10k; S=gc-llm-c075; AR=(us-central1 us-east5) ;;
    curation-resiliparse_c075_10k_*) DS=resiliparse_c075_10k; S=resiliparse-c075; AR=(us-central2) ;;
  esac
  [[ $run == *_mix_mmlu_* ]] && A=mmlu || A=olmixexact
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
  (( ${#AR} == 1 )) && best=${AR[1]}
  REGION[$cell]=$best; ARM[$cell]="$DS $S $A"
  log "plan: ${run#curation-${DS}_mix_} -> $best ($steps)"
done
[[ $GO == --go ]] || { log "dry run; pass --go to relaunch ${#REGION} cell(s)"; exit 0; }

typeset -A SHORT; SHORT=(us-central1 c1 us-east5 e5 us-central2 c2 any any)
for key in ${(u)${(v)ARM}}; do
  DS=${key%% *}; S=${${key#* }% *}; A=${key##* }
  BASE=/michaelryan/10k-natural-$S-10k-mix-$A-b
  if [[ $A == mmlu ]]; then
    M=(${DS}_mix_mmlu_stem_clp_r100k20_lambda0p05 ${DS}_mix_mmlu_humanities_clp_r100k20_lambda0p05 ${DS}_mix_mmlu_social_sciences_clp_r100k20_lambda0p05); W=(512 1536); B=3e20
  else
    M=(${DS}_mix_olmixexact_lambda0p01); W=(512 1536 2432); B=9e20
  fi
  [[ $DS == resiliparse_c075_10k ]] && AR=(us-central2) || AR=(us-central1 us-east5)
  n=$(q "SELECT job_id FROM jobs WHERE job_id LIKE '$BASE-r%' AND depth=1" '^/michaelryan' | sed -E 's|.*-b-r([0-9]+).*|\1|' | sort -n | tail -1)
  n=$(( ${n:-0} + 1 ))
  for r in $AR any; do
    only=()
    for cell in ${(k)REGION}; do [[ ${ARM[$cell]} == $key && ${REGION[$cell]} == $r ]] && only+=(${${cell#curation-curation-}#${DS}_mix_}); done
    (( ${#only} )) || continue
    name=${BASE#/michaelryan/}-r$n${SHORT[$r]}
    out=$("${IRIS[@]}" job run "${EXC[@]}" --region us-central2 --no-preemptible --priority batch --cpu 4 --memory 2GB --no-wait \
      --job-name $name -e WANDB_API_KEY "$WANDB_API_KEY" -e HF_TOKEN "$HF_TOKEN" -- \
      python experiments/scaling_law_sweeps/launch_10k_natural.py --methods $M --widths $W --max-budget $B \
      --allowed-regions ${=${${r:#any}:-$AR}} --child-priority batch --only $only 2>&1 | grep -oE 'Job submitted: [^ ]*|rror.*' | tail -1)
    log "$S $A $r: ${#only} cell(s) -> $out"
  done
done
