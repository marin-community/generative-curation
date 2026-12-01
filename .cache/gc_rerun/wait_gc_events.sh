#!/bin/bash
# Exit with a message when, for the c075 re-runs: a mix-arm cell fails; a batch arm coordinator (-b) ends; a swarm/arm eval
# wave fails; a fit fails; or a fit/arm chain logs a milestone (gate passed, fits submitted, coordinator launched, STOP).
# Also: a mix-arm eval driver logs a failure or finishes. Iris DB + local logs only; retries across laptop sleep.
cd /Users/michaelryan/Documents/School/Stanford/Research/marin
export IRIS_REVISION_DATE=$(date -u +%F)
fts=$(date -u "+%m-%d %H:%M:%SZ"); t0=$(( $(date +%s) * 1000 ))
mixbase=""; for f in .cache/gc_rerun/mix_eval_driver_*.log; do mixbase+=$(grep -E "FAILED|NOT launched|all mix-arm" $f | sed "s|^|$(basename $f): |"); done
q() { timeout 150 uv run --no-sync iris --cluster marin query "$1" 2>/dev/null | grep -E "michaelryan|^curation-curation"; }
while true; do
  dead=$(q "SELECT job_id, state FROM jobs WHERE job_id LIKE '/michaelryan/10k-natural-%c075-10k-mix-%-b%/%' AND depth=2 AND state IN (5,7) AND finished_at_ms > $t0 AND error NOT LIKE '%Failed to fetch%'")
  coords=$(q "SELECT job_id, state FROM jobs WHERE job_id LIKE '/michaelryan/10k-natural-%c075-10k-mix-%-b%' AND depth=1 AND state NOT IN (1,2,3) AND finished_at_ms > $t0 AND state <> 6")
  wavefail=$(q "SELECT job_id, state FROM jobs WHERE depth=1 AND state IN (5,7) AND (job_id LIKE '/michaelryan/olmix-swarm-%-c075-w%' OR job_id LIKE '/michaelryan/olmix-bpb-%c075%' OR job_id LIKE '/michaelryan/mmlu-%c075%')")
  evalchild=$(q "SELECT job_id, state FROM jobs WHERE depth=2 AND state IN (5,7) AND finished_at_ms > $t0 AND (job_id LIKE '/michaelryan/olmix-bpb-%c075%/%' OR job_id LIKE '/michaelryan/mmlu-models-%c075%/%')")
  # cells neither succeeded nor live under any coordinator (checked 30 min after start so fresh relaunches have children)
  orph=""; dup=""
  if (( $(date +%s) * 1000 - t0 > 1800000 )); then
    orph=$(q "SELECT substr(job_id, instr(job_id,'curation-curation')) FROM jobs WHERE job_id LIKE '/michaelryan/10k-natural-%c075-10k-mix-%-b%/%' AND depth=2 GROUP BY 1 HAVING max(state IN (1,2,3,4,9))=0" | sed 's/^/ORPHAN /')
  fi
  dup=$(q "SELECT substr(job_id, instr(job_id,'curation-curation')), count(*) FROM jobs WHERE job_id LIKE '/michaelryan/10k-natural-%c075-10k-mix-%-b%/%' AND depth=2 AND state IN (1,2,3,9) GROUP BY 1 HAVING count(*)>1" | sed 's/^/DUP-LIVE /')
  fitfail=$(q "SELECT job_id, state FROM jobs WHERE depth=1 AND state IN (5,7) AND job_id LIKE '/michaelryan/olmix-fit-%c075%'")
  chain=$(cat .cache/gc_rerun/evals_to_fits_*.log .cache/gc_rerun/fit_then_arms_*.log .cache/gc_rerun/rebundle.log 2>/dev/null \
    | awk -v t="$fts" '/^[0-9][0-9]-[0-9][0-9] / && ($1" "$2) > t' \
    | grep -E "GATE PASSED|STOP|FITS SUBMITTED|LAUNCHED|both coordinators|rror")
  mixm=""; n=0; for f in .cache/gc_rerun/mix_eval_driver_*.log; do mixm+=$(grep -E "FAILED|NOT launched|all mix-arm" $f | sed "s|^|$(basename $f): |"); done
  [[ -n "$mixm" && "$mixm" != "$mixbase" ]] || mixm=""
  if [[ -n "$dead$coords$wavefail$evalchild$orph$dup$fitfail$chain$mixm" ]]; then
    echo "$(date -u +%H:%MZ)"; echo "$dead"; echo "$coords"; echo "$wavefail"; echo "$evalchild"; echo "$orph" | head -20; echo "$dup"; echo "$fitfail"; echo "$chain" | head -8; echo "$mixm" | tail -5; exit 0
  fi
  sleep 600
done
