#!/bin/zsh
# c075 re-run fits -> vendored mixtures -> paper mix-arm coordinators, adapted from .cache/nemotron_repro/fit_then_arms.sh.
# Usage: fit_then_arms.sh <gc_cascade_c075_10k|gc_llm_c075_10k|resiliparse_c075_10k>
# Per group, waits (Iris DB only) until every fit it vendors succeeded, vendors them, checks each used mixture (363
# swarm runs; every weighted cell is in the grid store of every arm region), then submits its coordinator:
#   general: olmixexact λ0.01 R30B k20, widths 512/1536/2432 up to 9e20 (25 cells)
#   mmlu:    3 MMLU-domain mixes λ0.05 R100B k20, widths 512/1536 up to 3e20 (54 cells)
# Coordinators and cells run at batch priority (user: everything on the reserved quota at batch).
# Arm regions = where the grid store lives: GC-Cascade/GC-LLM us-central1 + us-east5; Resiliparse us-central2.
# Exits once both coordinators are submitted; stops (exit 1) on any failed fit or check. Never cancels anything.
set -u
cd /Users/michaelryan/Documents/School/Stanford/Research/marin
set -a; source .env; set +a
export IRIS_REVISION_DATE=$(date -u +%F)
IRIS=(uv run --no-sync iris --cluster marin)
DS=$1
typeset -A SHORTS FITREGS ARMREGS
SHORTS=(gc_cascade_c075_10k gc-cascade-c075 gc_llm_c075_10k gc-llm-c075 resiliparse_c075_10k resiliparse-c075)
FITREGS=(gc_cascade_c075_10k us-central1 gc_llm_c075_10k us-central1 resiliparse_c075_10k us-central2)
ARMREGS=(gc_cascade_c075_10k "us-central1 us-east5" gc_llm_c075_10k "us-central1 us-east5" resiliparse_c075_10k "us-central2")
SHORT=${SHORTS[$DS]}; AR=(${=ARMREGS[$DS]})
FIT=gs://marin-${FITREGS[$DS]}/metadata/olmix/$DS
EXC=(--exclude '^\.cache/' --exclude '^experiments/scaling_law_sweeps/dclm_core/custom_tasks/' --exclude '^vendor/evalchemy/' --exclude '^docs/' --exclude '^mixtrends\.html$' --exclude '^scripts/ray_multihost_vllm/' --exclude '^experiments/baseline_collection/[^/]*\.html$' --exclude '^tests/')
log() { echo "$(date -u "+%m-%d %H:%M:%SZ") $*"; }
count() { timeout 150 "${IRIS[@]}" query "$1" 2>/dev/null | awk 'NR>1 && $1 ~ /^[0-9]+$/ {print $1}' | tail -1; }

typeset -A FITS ARMS COORD WIDTHS BUDGET LAUNCHED
FITS[mmlu]=""
for cat in stem humanities social_sciences; do for kl in 05 01; do for R in 3e10 1e11; do
  rf=${R/e/e+}
  FITS[mmlu]+="mmlu_$cat-kl0p$kl-$R|fit_mmlu_${cat}_clp_kl0p$kl/mix_R${rf}_k20.json|_mmlu_${cat}_clp_lambda0p$kl "
done; done; done
FITS[general]="olmixexact-kl0p01-3e10|fit_olmix_exact_kl0p01/mix_R3e+10_k20.json|_olmixexact_lambda0p01 "
ARMS[mmlu]="${DS}_mix_mmlu_stem_clp_r100k20_lambda0p05 ${DS}_mix_mmlu_humanities_clp_r100k20_lambda0p05 ${DS}_mix_mmlu_social_sciences_clp_r100k20_lambda0p05"
ARMS[general]="${DS}_mix_olmixexact_lambda0p01"
# "-b": batch-priority relaunch (user 11-19: everything on the reserved quota runs at batch).
COORD=(general 10k-natural-$SHORT-10k-mix-olmixexact-b mmlu 10k-natural-$SHORT-10k-mix-mmlu-b)
WIDTHS=(general "512 1536 2432" mmlu "512 1536")
BUDGET=(general 9e20 mmlu 3e20)
LAUNCHED=(general 0 mmlu 0)

fit_states() {  # group -> "<n_jobs> <n_succeeded> <n_failed>"
  local like="" e
  for e in ${=FITS[$1]}; do like+="job_id='/michaelryan/olmix-fit-$DS-${e%%|*}' OR "; done
  like=${like% OR }
  echo "$(count "SELECT count(*) FROM jobs WHERE $like") $(count "SELECT count(*) FROM jobs WHERE ($like) AND state=4") $(count "SELECT count(*) FROM jobs WHERE ($like) AND state IN (5,6,7,8)")"
}

vendor_and_check() {  # group -> 0 if every fit vendored and every used arm validated
  local g=$1 e rest src tag
  for e in ${=FITS[$g]}; do
    rest=${e#*|}; src=$FIT/${rest%%|*}; tag=${rest#*|}
    timeout 600 uv run --no-sync python -m experiments.data_mixing.vendor_olmix_mixture --src $src --grid-corpus $DS \
      --mixture-tag $tag 2>&1 | grep -E "INFO|rror" | tail -1
    [[ ${pipestatus[1]} == 0 ]] || { log "STOP: vendoring $src failed"; return 1; }
  done
  timeout 900 uv run --no-sync python - $DS "$AR" ${=ARMS[$g]} <<'PY'
import json, pathlib, sys
from experiments.data_mixing.olmix_domains import load_grid_domains
from experiments.scaling_law_sweeps.curation_plan import METHODS
cells = {r: {d.name for d in load_grid_domains(sys.argv[1], r)} for r in sys.argv[2].split()}
for name in sys.argv[3:]:
    m = METHODS[name]
    vendored = json.loads((pathlib.Path(".") / m.mixture_rel_path).read_text())
    assert vendored["swarm_runs"] == 363, (name, vendored["swarm_runs"])
    w = m.load_weights()
    for r, have in cells.items():
        missing = set(w) - have
        assert not missing, (name, r, sorted(missing)[:5])
    print(f"ARM_OK {name}: {len(w)} cells, swarm_runs=363, R={vendored['requested_tokens']:.0e}, kl={vendored['kl_reg']}")
PY
}

launch_coord() {  # group -> job id
  local g=$1
  # Coordinators (CPU only) in us-central2: the us-central1 CPU pool sits at its VM cap.
  "${IRIS[@]}" job run "${EXC[@]}" --region us-central2 --no-preemptible --priority batch --cpu 4 --memory 2GB --no-wait \
    --job-name ${COORD[$g]} -e WANDB_API_KEY "$WANDB_API_KEY" -e HF_TOKEN "$HF_TOKEN" -- \
    python experiments/scaling_law_sweeps/launch_10k_natural.py --methods ${=ARMS[$g]} --widths ${=WIDTHS[$g]} \
    --max-budget ${BUDGET[$g]} --allowed-regions $AR --child-priority batch 2>&1 \
    | grep -o '/michaelryan/[^ ]*' | tail -1
}

log "fit_then_arms start $DS (fits $FIT, arm regions $AR)"
while true; do
  for g in mmlu general; do
    (( LAUNCHED[$g] )) && continue
    want=$(echo ${=FITS[$g]} | wc -w | tr -d ' ')
    read n ok bad <<< "$(fit_states $g)"
    [[ -z ${bad:-} ]] && continue  # controller unreachable (laptop asleep); retry next round
    (( bad > 0 )) && { log "STOP: $bad $g fit(s) failed or were killed"; exit 1; }
    (( n == want && ok == want )) || continue
    log "$g: all $want fits succeeded; vendoring"
    out=$(vendor_and_check $g) || { echo "$out"; log "STOP: $g vendor/check failed"; exit 1; }
    echo "$out"
    [[ $(echo "$out" | grep -c ARM_OK) == $(echo ${=ARMS[$g]} | wc -w | tr -d ' ') ]] || { log "STOP: $g arm check incomplete"; exit 1; }
    jid=$(launch_coord $g)
    [[ -n $jid ]] || { log "STOP: $g coordinator submit failed"; exit 1; }
    log "$g: LAUNCHED $jid"
    LAUNCHED[$g]=1
  done
  (( LAUNCHED[general] && LAUNCHED[mmlu] )) && { log "both coordinators launched"; exit 0; }
  sleep 600
done
