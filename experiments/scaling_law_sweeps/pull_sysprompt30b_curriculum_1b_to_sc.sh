#!/usr/bin/env bash
# Pull the 998M data-order (curriculum) sysprompt checkpoints from GCS onto SC and verify them.
#
# Run ON scdt (the SC data-transfer node), where gcloud is authenticated:
#
#     rsync -av pull_sysprompt30b_curriculum_1b_to_sc.sh scdt.stanford.edu:~/ && \
#         ssh scdt.stanford.edu 'SEEDS="0 1 2" bash ~/pull_sysprompt30b_curriculum_1b_to_sc.sh'
#
# Layout written under $DST (default: the shared sysprompt models dir):
#     curriculum_998m/seed{0,1,2}/{prompted-bare,bare-prompted,bare-prompted-bare}/
# plus README_curriculum_1b.md. Each model dir gets a SOURCE file naming its run and step.
# SEEDS selects which seeds to pull. Idempotent: a model whose safetensors md5 already matches
# GCS is skipped.
set -euo pipefail

export PATH=/juice2/scr2/nlp/personal-rm/google-cloud-sdk/bin:$PATH
export CLOUDSDK_CONFIG=/juice2/scr2/nlp/personal-rm/.gcloud
command -v gcloud >/dev/null || { echo "gcloud not found" >&2; exit 1; }
BUCKET=gs://marin-us-central1/checkpoints/isoflop-curation
DST=${DST:-/juice2/scr2/nlp/personal-rm/dclm_sysprompts/models}
SEEDS=${SEEDS:-"0 1 2"}
declare -A NAMES=([SB]=prompted-bare [BS]=bare-prompted [BSB]=bare-prompted-bare)

gcs_md5() { gcloud storage hash --hex --skip-crc32c "$1" | awk '/md5/ {print $NF}'; }

failed=()
pull() {  # pull <run name> <dest dir>
  local run=$1 dst=$2
  local hf; hf=$(gcloud storage ls "$BUCKET/$run/hf/" | sed 's#/$##' | awk -F'step-' '{print $2" "$0}' | sort -n | tail -1 | cut -d' ' -f2)
  [[ -n "$hf" ]] || { echo "MISSING $run (no hf export)" >&2; failed+=("$dst"); return; }
  local want; want=$(gcs_md5 "$hf/model.safetensors")
  if [[ -f "$dst/model.safetensors" ]] && [[ "$(md5sum "$dst/model.safetensors" | cut -c1-32)" == "$want" ]]; then
    echo "OK      $dst (already verified)"; return
  fi
  echo "PULL    $hf -> $dst"
  mkdir -p "$dst"
  gcloud storage cp -r "$hf/*" "$dst/"
  echo "$run ${hf##*/}" > "$dst/SOURCE"
  local have; have=$(md5sum "$dst/model.safetensors" | cut -c1-32)
  if [[ "$have" == "$want" ]]; then echo "OK      $dst md5=$have"; else echo "BAD     $dst local=$have gcs=$want" >&2; failed+=("$dst"); fi
}

P=curation-sysprompt30b_998m_4p8e19
for seed in $SEEDS; do
  suf=$([[ $seed == 0 ]] && echo "" || echo "-s$seed")
  for arm in SB BS BSB; do
    pull "${P}_${arm}-expFM_natural-5e+19-d1536-L16-B32${suf}" "$DST/curriculum_998m/seed$seed/${NAMES[$arm]}"
  done
done

gcloud storage cp "$BUCKET/README_sysprompt30b_curriculum_1b.md" "$DST/README_curriculum_1b.md"
echo "failed: ${#failed[@]}"; (( ${#failed[@]} == 0 ))
