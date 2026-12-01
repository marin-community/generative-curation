#!/bin/zsh
# Seed-noise probe of GCC MMLU social_sciences 2e19-d1536 (user 11-26): wait for the seed-7 training cell to finish,
# then submit its mmlu_sl_verb 5-shot eval (same submit as mix_eval_driver's mmlu group, us-central2, batch), wait for
# it, and exit. Iris DB only; retries across laptop sleep. Log: .cache/gc_rerun/seed_probe_then_eval.log
set -u
cd /Users/michaelryan/Documents/School/Stanford/Research/marin
set -a; source .env; set +a
export IRIS_REVISION_DATE=$(date -u +%F)
IRIS=(uv run --no-sync iris --cluster marin)
EXCL=(--exclude '^\.cache/' --exclude '^experiments/scaling_law_sweeps/dclm_core/custom_tasks/' --exclude '^vendor/evalchemy/' --exclude '^docs/' --exclude '^mixtrends\.html$' --exclude '^scripts/ray_multihost_vllm/' --exclude '^experiments/baseline_collection/[^/]*\.html$' --exclude '^tests/')
RUN=curation-gc_cascade_c075_10k_mix_mmlu_social_sciences_clp_r100k20_lambda0p05-expFM_natural-2e+19-d1536-L16-B16-seed7
TRAIN=/michaelryan/seed-probe-gcc075-mmlu-soc-2e19-d1536-s7/curation-$RUN
EVAL=mmlu-models-gc-cascade-c075-seedprobe-soc2e19-s7
MAN=experiments/core_eval_manifests/mmlu_models_gc_cascade_c075_seedprobe_soc2e19_s7.txt
log() { echo "$(date -u "+%m-%d %H:%M:%SZ") $*"; }
state() { timeout 300 "${IRIS[@]}" query "SELECT state FROM jobs WHERE job_id='$1'" 2>/dev/null | grep -oE '^\s*[0-9]+\s*$' | tr -d ' ' | tail -1; }

while true; do
  s=$(state $TRAIN)
  [[ $s == 4 ]] && break
  [[ $s == 5 || $s == 6 || $s == 7 ]] && { log "training job ended in state $s; not launching eval"; exit 1; }
  sleep 600
done
log "training succeeded"

if [[ -z $(state /michaelryan/$EVAL) ]]; then
  printf 'run_name,region,output_path\n%s,us-central2,gs://marin-us-central2/checkpoints/isoflop-curation/%s\n' $RUN $RUN > $MAN
  out=$("${IRIS[@]}" job run --no-wait --region us-central2 --cpu 2 --memory 4GB --enable-extra-resources --no-preemptible \
    --priority batch --job-name $EVAL -e HF_TOKEN "$HF_TOKEN" -e WANDB_API_KEY "$WANDB_API_KEY" "${EXCL[@]}" \
    -- python -m experiments.data_mixing.launch_mmlu_models --manifest $MAN --launch --child-priority batch \
    --children-non-preemptible --keepalive-timeout 172800 2>&1 | grep -oE 'Job submitted: [^ ]*|rror.*' | tail -1)
  log "eval: $out"
  [[ $out == "Job submitted: "* ]] || exit 1
fi

while true; do
  s=$(state /michaelryan/$EVAL)
  [[ $s == 4 ]] && { log "eval succeeded"; exit 0; }
  [[ $s == 5 || $s == 6 || $s == 7 ]] && { log "eval ended in state $s"; exit 1; }
  sleep 600
done
