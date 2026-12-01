#!/bin/bash
# Wait until the GCC driver has launched the eval for the last trained cell (mmlu wave after 05:50Z 11-27) and every
# GCC eval wave (mmlu-models-gc-cascade-c075-w*, olmix-bpb-gc-cascade-c075-mix-w*) has left the live set. Iris DB +
# local driver log only; retries across laptop sleep.
cd /Users/michaelryan/Documents/School/Stanford/Research/marin
export IRIS_REVISION_DATE=$(date -u +%F)
L=.cache/gc_rerun/mix_eval_driver_gc_cascade_c075_10k.log
until grep -qE '^0[5-9]:[0-9:]+Z mmlu: launched|^1[0-9]:[0-9:]+Z mmlu: launched' <(sed -n '/^04:51:25Z/,$p' $L | tail -n +2); do sleep 120; done
echo "$(date -u +%H:%MZ) last GCC wave launched: $(grep 'mmlu: launched' $L | tail -1)"
while true; do
  out=$(timeout 300 uv run --no-sync iris --cluster marin query "SELECT job_id, state FROM jobs WHERE depth=1 AND (job_id LIKE '/michaelryan/mmlu-models-gc-cascade-c075-w%' OR job_id LIKE '/michaelryan/olmix-bpb-gc-cascade-c075-mix-w%') AND state IN (1,2,3,9)" 2>/dev/null)
  if [[ -n $out ]] && ! grep -q '^/michaelryan' <<<"$out" && grep -q 'job_id' <<<"$out"; then
    echo "$(date -u +%H:%MZ) all GCC eval waves finished"
    timeout 300 uv run --no-sync iris --cluster marin query "SELECT job_id, state FROM jobs WHERE depth=1 AND (job_id LIKE '/michaelryan/mmlu-models-gc-cascade-c075-w5%' OR job_id LIKE '/michaelryan/olmix-bpb-gc-cascade-c075-mix-w49%')" 2>/dev/null | grep '^/michaelryan'
    exit 0
  fi
  sleep 600
done
