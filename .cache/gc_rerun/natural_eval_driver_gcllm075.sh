#!/bin/zsh
# Launch OLMix BPB eval waves for the GC-LLM shipped-dedup (c075 + decon v4) natural grid arm as their cells finish.
# Event-driven on Iris state (controller DB, free): GCS is read (manifest build + export check) only when a sweep's
# succeeded-cell count has risen by MIN_BATCH (or reached CELLS) since its last wave AND none of its waves is in
# flight, so an in-flight cell is never queued twice. Exits once both sweeps have all CELLS covered.
# Usage: natural_eval_driver_full.sh <first_wave_number> <cells_covered>   (gc_llm_c075_10k_natural; cells train in us-central1 -> preemptible eval children)
# Done cells are counted under the sweep coordinator and its relaunch coordinators (<coord>-r*), all at depth 2.
set -u
cd /Users/michaelryan/Documents/School/Stanford/Research/marin
set -a; source .env; set +a
IRIS=(uv run --no-sync iris --cluster marin)
EXCL=(--exclude '^\.cache/' --exclude '^experiments/scaling_law_sweeps/dclm_core/custom_tasks/' --exclude '^vendor/evalchemy/' --exclude '^docs/' --exclude '^mixtrends\.html$' --exclude '^scripts/ray_multihost_vllm/' --exclude '^experiments/baseline_collection/[^/]*\.html$' --exclude '^tests/')
TASKS=$(cat .cache/dclm_repro/bpb60_tasks.txt)
MIN_BATCH=3; CELLS=25; INTERVAL=1800
METHODS=(gc_llm_c075_10k_natural)
typeset -A COORD SHORT COVERED
COORD=(gc_llm_c075_10k_natural /michaelryan/10k-natural-gc-llm-c075-10k)
SHORT=(gc_llm_c075_10k_natural gc-llm-c075)
WAVE=$1; COVERED=(gc_llm_c075_10k_natural $2)
log() { echo "$(date -u +%H:%M:%SZ) $*"; }
count() { "${IRIS[@]}" query "$1" 2>/dev/null | grep -oE '^\s*[0-9]+\s*$' | tr -d ' ' | tail -1; }

launch_wave() {  # method -> builds, verifies, launches; returns 0 if a wave was launched
  local m=$1 manifest=experiments/core_eval_manifests/olmo_bpb_$1_w$WAVE.txt rows bad jid
  export IRIS_REVISION_DATE=$(date -u +%F)
  timeout 1800 uv run --no-sync python -m experiments.scaling_law_sweeps.olmo_bpb.build_curation_bpb_manifest --method $m \
    --out $manifest --skip-evaluated >/dev/null 2>&1 || { log "$m: manifest build FAILED"; return 1; }
  rows=$(( $(wc -l < $manifest) - 1 ))
  (( rows > 0 )) || { log "$m: nothing new to evaluate"; rm -f $manifest; return 1; }
  out=$(timeout 1200 uv run --no-sync python .cache/fineweb_repro/verify_manifest_exports.py $manifest 2>/dev/null)
  bad=$(( rows - $(echo "$out" | grep -c "^curation-.* FULL ") ))  # uv warnings and hung reads count as not verified
  (( bad == 0 )) || { log "$m: $bad of $rows exports not FULL; wave w$WAVE NOT launched (check $manifest)"; return 1; }
  jid=$("${IRIS[@]}" job run --no-wait --region us-central2 --cpu 2 --memory 4GB --enable-extra-resources --no-preemptible \
    --priority interactive --job-name olmix-bpb-${SHORT[$m]}-w$WAVE -e HF_TOKEN "$HF_TOKEN" -e WANDB_API_KEY "$WANDB_API_KEY" \
    "${EXCL[@]}" -- python -m experiments.scaling_law_sweeps.olmo_bpb.launch_olmo_bpb_manifest --manifest $manifest \
    --launch --tasks "$TASKS" --child-priority interactive --keepalive-timeout 172800 2>&1 \
    | sed -n 's|.*Job submitted: \(/michaelryan/[^ ]*\).*|\1|p' | tail -1)
  [[ -n "$jid" ]] || { log "$m: SUBMIT FAILED for w$WAVE"; return 1; }
  log "$m: launched $jid ($rows cells)"
}

log "driver start: wave w$WAVE, covered gcllm075=${COVERED[gc_llm_c075_10k_natural]}"
while true; do
  finished=0
  for m in $METHODS; do
    done_cells=$(count "SELECT count(*) FROM jobs WHERE job_id LIKE '${COORD[$m]}%' AND depth=2 AND state=4")
    inflight=$(count "SELECT count(*) FROM jobs WHERE job_id LIKE '/michaelryan/olmix-bpb-${SHORT[$m]}-w%' AND depth=1 AND state IN (1,2,3)")
    [[ -z "$done_cells" || -z "$inflight" ]] && { log "controller unreachable; retrying"; continue; }
    (( COVERED[$m] >= CELLS && inflight == 0 )) && { (( finished++ )); continue; }
    (( inflight > 0 )) && continue
    new=$(( done_cells - COVERED[$m] ))
    if (( new >= MIN_BATCH || (done_cells >= CELLS && new > 0) )); then
      log "$m: $done_cells cells done ($new new)"
      launch_wave $m && (( WAVE++ ))
      COVERED[$m]=$done_cells
    fi
  done
  (( finished == ${#METHODS} )) && { log "all $CELLS cells evaluated"; exit 0; }
  sleep $INTERVAL
done
