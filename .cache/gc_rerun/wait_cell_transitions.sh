#!/bin/bash
# Exit with a diff when any live c075 mix-arm cell (or Nemotron full general cell) changes run status:
# finishes (drops out of the live set), loses its slice (preempted), or starts running. GC-LLM slice flips are ignored (finishes still fire). Iris DB only, every 10 min; retries across laptop sleep.
cd /Users/michaelryan/Documents/School/Stanford/Research/marin
export IRIS_REVISION_DATE=$(date -u +%F)
snap() {
  timeout 300 uv run --no-sync iris --cluster marin query "SELECT j.job_id, j.state, coalesce(sum(t.state=3),0) > 0 AS running FROM jobs j LEFT JOIN tasks t ON t.job_id=j.job_id AND t.state!=11 WHERE j.depth=2 AND j.state IN (1,2,3,9) AND (j.job_id LIKE '/michaelryan/10k-natural-%c075-10k-mix-%-b-r%c2/%' OR j.job_id LIKE '/michaelryan/10k-natural-nemotron-repro-full-10k-mix-olmixexact-r1usc1/%') GROUP BY j.job_id ORDER BY j.job_id" 2>/dev/null \
    | grep '^/michaelryan' | sed -E 's|^/michaelryan/10k-natural-([a-z0-9-]+)-10k-mix-[a-z]+-b?-?r[0-9a-z]+/curation-curation-[a-z0-9_]+_10k_mix_|\1 |; s/_clp_r100k20_lambda0p05-expFM_natural-/ /; s/_lambda0p01-expFM_natural-/ /; s/-L[0-9]+-B[0-9]+//' | awk '{r = ($1 == "gc-llm-c075" && $3 !~ /^9e\+20/) ? "" : "running=" $5; print $1, $2, $3, "state=" $4, r}'
}
base=""
until [[ -n $base ]]; do base=$(snap); [[ -n $base ]] || sleep 60; done
while true; do
  sleep 600
  cur=$(snap)
  [[ -z $cur ]] && continue
  if [[ $cur != "$base" ]]; then
    echo "$(date -u +%m-%dT%H:%MZ) cell transition:"
    diff <(echo "$base") <(echo "$cur") | grep -E '^[<>]'
    exit 0
  fi
done
