#!/bin/zsh
# Top up marin-us-central1/metadata/mmlu_target_models/rollup.csv with every VERIFIED MMLU eval not yet in it, one region
# at a time (us-central1, us-east5, us-central2) so no ~228 MB results.json crosses regions and there is never more than
# one writer. Each job runs consolidate_model_evals with BUCKETS narrowed to its own bucket (.cache/dclm_repro/
# rollup_one_region.py, passed inline because .cache/ is excluded from bundles). The first job backs up the rollup.
# Usage: mmlu_rollup_chain.sh <backup-suffix>      Log: .cache/gc_rerun/mmlu_rollup_chain.log
set -u
cd /Users/michaelryan/Documents/School/Stanford/Research/marin
export IRIS_REVISION_DATE=$(date -u +%F)
IRIS=(uv run --no-sync iris --cluster marin)
EXC=(--exclude '^\.cache/' --exclude '^experiments/scaling_law_sweeps/dclm_core/custom_tasks/' --exclude '^vendor/evalchemy/' --exclude '^docs/' --exclude '^mixtrends\.html$' --exclude '^scripts/ray_multihost_vllm/' --exclude '^experiments/baseline_collection/[^/]*\.html$' --exclude '^tests/')
CODE=$(cat .cache/dclm_repro/rollup_one_region.py)
backup=$1
log() { echo "$(date -u "+%m-%d %H:%M:%SZ") $*"; }
typeset -A SHORT; SHORT=(us-central1 c1 us-east5 e5 us-central2 c2)
for r in us-central1 us-east5 us-central2; do
  name=mmlu-rollup-topup-${SHORT[$r]}-$(date -u +%m%d%H%M)
  out=$("${IRIS[@]}" job run "${EXC[@]}" --region $r --preemptible --priority batch --cpu 4 --memory 12GB --enable-extra-resources --no-wait \
    --job-name $name -- python -c "$CODE" marin-$r $backup 2>&1 | grep -oE 'Job submitted: [^ ]*|rror.*' | tail -1)
  log "$r: $out"
  [[ $out == "Job submitted: "* ]] || continue
  job=${out#Job submitted: }
  until st=$(timeout 900 "${IRIS[@]}" job wait $job 2>/dev/null | tail -1) && [[ -n $st ]]; do sleep 60; done
  log "$r: $job -> $st"
  backup=none
done
log "chain done"
