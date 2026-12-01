#!/bin/zsh
# Submit one c075 OLMix fit (same command as evals_to_fits.sh). Usage: launch_fit.sh <corpus> <metric> <kl> <R>
set -u
cd /Users/michaelryan/Documents/School/Stanford/Research/marin
export IRIS_REVISION_DATE=$(date -u +%F)
IRIS=(uv run --no-sync iris --cluster marin)
DS=$1
typeset -A SHORT FITREG REGIONS
SHORT=(gc_cascade_c075_10k gc-cascade-c075 gc_llm_c075_10k gc-llm-c075 resiliparse_c075_10k rslp-c075)
FITREG=(gc_cascade_c075_10k us-central1 gc_llm_c075_10k us-central1 resiliparse_c075_10k us-central2)
REGIONS=(gc_cascade_c075_10k "us-central1 us-central2 us-east5 us-east1" gc_llm_c075_10k "us-central1 us-central2 us-east5 us-east1" resiliparse_c075_10k "us-central2")
S=${SHORT[$DS]}; FR=${FITREG[$DS]}; RS=(${=REGIONS[$DS]})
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
launch_fit $2 $3 $4
