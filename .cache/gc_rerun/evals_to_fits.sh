#!/bin/zsh
# c075 swarm evals -> 13 OLMix fits (12 MMLU-domain CLP + 1 olmix_exact BPB), adapted from .cache/nemotron_repro/evals_to_arms.sh.
# Usage: evals_to_fits.sh <gc_cascade_c075_10k|gc_llm_c075_10k|resiliparse_c075_10k>
# Waits on Iris state (controller DB, free) until no olmix-swarm-{mmlu,bpb}-<short>-w* child is live, then counts results.json
# per namespace in GCS. Below 363/363 it re-counts only after more eval children have succeeded, so GCS is not polled.
# At 363/363 it mirrors MMLU results into the fit region (fits read ~79 GB of MMLU outputs, which must be in-region) and
# submits the 13 fits one at a time. Never fits below 363/363; never cancels anything.
set -u
cd /Users/michaelryan/Documents/School/Stanford/Research/marin
export IRIS_REVISION_DATE=$(date -u +%F)
IRIS=(uv run --no-sync iris --cluster marin)
DS=$1; K=363
typeset -A SHORT FITREG REGIONS
SHORT=(gc_cascade_c075_10k gc-cascade-c075 gc_llm_c075_10k gc-llm-c075 resiliparse_c075_10k rslp-c075)
FITREG=(gc_cascade_c075_10k us-central1 gc_llm_c075_10k us-central1 resiliparse_c075_10k us-central2)
REGIONS=(gc_cascade_c075_10k "us-central1 us-central2 us-east5 us-east1" gc_llm_c075_10k "us-central1 us-central2 us-east5 us-east1" resiliparse_c075_10k "us-central2")
S=${SHORT[$DS]}; FR=${FITREG[$DS]}; RS=(${=REGIONS[$DS]})
log() { echo "$(date -u "+%m-%d %H:%M:%SZ") $*"; }
count() { timeout 150 "${IRIS[@]}" query "$1" 2>/dev/null | awk 'NR>1 && $1 ~ /^[0-9]+$/ {print $1}' | tail -1; }
retry() { local out; for _ in 1 2 3 4 5; do out=$(timeout 1800 "$@" 2>/dev/null) && [[ -n $out ]] && { echo "$out"; return 0; }; sleep 120; done; return 1; }

launch_fit() {  # metric kl R
  local metric=$1 kl=$2 R=$3 kltag rtag out name extra=() rargs=()
  kltag=kl0p${kl#0.}
  rtag=$(python3 -c "print(f'{float(\"$R\"):.0e}'.replace('+',''))")
  if [[ $metric == bpb ]]; then
    out=gs://marin-$FR/metadata/olmix/$DS/fit_olmix_exact_${kltag}; name=olmixexact; extra=(--devset olmix_exact)
  else
    out=gs://marin-$FR/metadata/olmix/$DS/fit_${metric}_clp_${kltag}; name=$metric
  fi
  for r in $RS; do rargs+=(--region $r); done
  "${IRIS[@]}" job run --no-wait --region $FR --cpu 2 --memory 13GB --enable-extra-resources --extra cpu --extra mixing \
    --priority batch -e OMP_NUM_THREADS 2 -e MKL_NUM_THREADS 2 -e OPENBLAS_NUM_THREADS 2 -e RAYON_NUM_THREADS 2 \
    --job-name olmix-fit-$DS-${name}-${kltag}-${rtag} \
    --exclude '^\.cache/' --exclude '^experiments/scaling_law_sweeps/dclm_core/custom_tasks/' --exclude '^vendor/evalchemy/' \
    --exclude '^docs/' --exclude '^mixtrends\.html$' --exclude '^scripts/ray_multihost_vllm/' \
    --exclude '^experiments/baseline_collection/[^/]*\.html$' --exclude '^tests/' -- \
    python -m experiments.data_mixing.run_olmix_fit --corpus $DS "${rargs[@]}" \
    --manifest gs://marin-$FR/metadata/olmix/$DS/swarm_s42_K363.json --output-prefix $out --metric $metric "${extra[@]}" \
    --requested-tokens $R --repetition-factor 20 --kl-reg $kl --workers 2 2>&1 | grep -oE 'Job submitted: .*|rror.*' | tail -1
}

log "evals_to_fits start $DS (fit region $FR, score regions $RS)"
last_done=-1
while true; do
  live=$(count "SELECT count(*) FROM jobs WHERE job_id LIKE '/michaelryan/olmix-swarm-%-$S-w%/%' AND depth=2 AND state IN (1,2,3)")
  done_children=$(count "SELECT count(*) FROM jobs WHERE job_id LIKE '/michaelryan/olmix-swarm-%-$S-w%/%' AND depth=2 AND state=4")
  if [[ -n $live && -n $done_children ]] && (( live == 0 && done_children != last_done )); then
    last_done=$done_children
    res=$(retry uv run --no-sync python .cache/fineweb_repro/gate_counts.py $DS $K $RS) || { log "gate count failed; retrying"; last_done=-1; sleep 600; continue; }
    echo "$res" | head -12
    [[ $(echo "$res" | grep -c "unique=$K missing=0") == 2 ]] && break
    log "no live eval children but not $K/$K; waiting for more eval children to succeed (re-eval MISSING indices if this persists)"
  fi
  sleep 600
done
log "GATE PASSED: $K/$K results.json in both namespaces"

if [[ $FR == us-central1 ]]; then
  mir=$(retry uv run --no-sync python .cache/fineweb_repro/mirror_mmlu_results.py $DS $K us-east5 us-east1 us-central2) || { log "STOP: mirror failed"; exit 1; }
  log "$mir"
  [[ $mir == *"total_in_dst=$K"* ]] || { log "STOP: us-central1 does not hold all $K MMLU results"; exit 1; }
fi

for cat in stem humanities social_sciences; do
  for kl in 0.05 0.01; do
    for R in 3.0e10 1.0e11; do
      log "fit mmlu_$cat kl=$kl R=$R: $(launch_fit mmlu_$cat $kl $R)"
      sleep 20
    done
  done
done
log "fit bpb kl=0.01 R=3.0e10: $(launch_fit bpb 0.01 3.0e10)"
log "FITS SUBMITTED $DS"
