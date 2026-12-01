#!/bin/zsh
# Submit one swarm eval wave (MMLU 5-shot + 60-task BPB) for a c075 corpus from a prebuilt manifest.
# Usage: swarm_eval_submit.sh <short> <manifest> <wave> [--children-non-preemptible]
# Parents run on us-central2 CPU (us-central1's CPU pool is saturated by keep-alive coordinators);
# children are hard-pinned to each row's checkpoint region by the launchers.
set -u
cd /Users/michaelryan/Documents/School/Stanford/Research/marin
set -a; source .env; set +a
export IRIS_REVISION_DATE=$(date -u +%F)
IRIS=(uv run --no-sync iris --cluster marin)
EXCL=(--exclude '^\.cache/' --exclude '^experiments/scaling_law_sweeps/dclm_core/custom_tasks/' --exclude '^vendor/evalchemy/' --exclude '^docs/' --exclude '^mixtrends\.html$' --exclude '^scripts/ray_multihost_vllm/' --exclude '^experiments/baseline_collection/[^/]*\.html$' --exclude '^tests/')
SHORT=$1; MAN=$2; W=$3; shift 3; EXTRA=("$@")
TASKS=$(cat .cache/dclm_repro/bpb60_tasks.txt)
log() { echo "$(date -u "+%m-%d %H:%M:%SZ") $*"; }
submit() {  # job_name module extra-args...
  local name=$1 mod=$2; shift 2
  local jid
  jid=$("${IRIS[@]}" job run --no-wait --region us-central2 --cpu 2 --memory 4GB --enable-extra-resources --no-preemptible \
    --priority batch --job-name $name -e HF_TOKEN "$HF_TOKEN" -e WANDB_API_KEY "$WANDB_API_KEY" "${EXCL[@]}" \
    -- python -m $mod --manifest $MAN --launch --child-priority batch --keepalive-timeout 259200 "${EXTRA[@]}" "$@" 2>&1 \
    | sed -n 's|.*Job submitted: \(/michaelryan/[^ ]*\).*|\1|p' | tail -1)
  [[ -n "$jid" ]] || { log "SUBMIT FAILED $name"; return 1; }
  log "submitted $jid ($(( $(wc -l < $MAN) - 1 )) rows)"
}
submit olmix-swarm-mmlu-$SHORT-w$W experiments.data_mixing.launch_swarm_mmlu || exit 1
submit olmix-swarm-bpb-$SHORT-w$W experiments.scaling_law_sweeps.olmo_bpb.launch_olmo_bpb_manifest \
  --results-subpath 'metadata/olmix_swarm_bpb/{run_name}/' --tasks "$TASKS" || exit 1
