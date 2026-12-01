#!/bin/zsh
# Every 10 min, run rebundle_cells.sh --go on each live c075 mix-arm coordinator. rebundle_cells.sh exits early unless that
# coordinator's bundle is failing to fetch (controller /blobs HTTP 500), and only cancels cells with no running task, so
# healthy coordinators and running cells are untouched. Stops once no coordinator's bundle has failed for 6 h straight.
# Log: .cache/gc_rerun/rebundle.log
set -u
cd /Users/michaelryan/Documents/School/Stanford/Research/marin
export IRIS_REVISION_DATE=$(date -u +%F)
IRIS=(uv run --no-sync iris --cluster marin)
log() { echo "$(date -u "+%m-%d %H:%M:%SZ") $*"; }
quiet=0
while true; do
  coords=(${(f)"$(timeout 200 "${IRIS[@]}" query "SELECT job_id FROM jobs WHERE job_id LIKE '/michaelryan/10k-natural-%c075-10k-mix-%-b%' AND depth=1 AND state=3" 2>/dev/null | grep '^/michaelryan' | awk '{print $1}')"})
  acted=0
  for c in $coords; do
    [[ -z $c ]] && continue
    out=$(zsh .cache/gc_rerun/rebundle_cells.sh $c --go 2>&1)
    [[ $out != *"nothing to do"* ]] && acted=1
    [[ $out == *"Job submitted"* || $out == *cancelled* || $out == *rror* ]] && echo "$out" | grep -v "plan:"
  done
  (( acted )) && quiet=0 || (( quiet++ ))
  (( quiet >= 36 )) && { log "no failing coordinator bundle for 6 h; exiting"; exit 0; }
  sleep 600
done
