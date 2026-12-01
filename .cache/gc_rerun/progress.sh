#!/bin/zsh
# Print train progress (step/total, s/it, ETA hours) for every live c075 mix-arm cell and the Nemotron 1B MMLU cells,
# from the last 30 min of Iris logs. Cells with no recent progress line print "no recent progress".
cd /Users/michaelryan/Documents/School/Stanford/Research/marin
export IRIS_REVISION_DATE=$(date -u +%F)
IRIS=(uv run --no-sync iris --cluster marin)
jobs=(${(f)"$(timeout 200 $IRIS query "SELECT job_id FROM jobs WHERE depth=2 AND state IN (1,2,3,9) AND (job_id LIKE '/michaelryan/10k-natural-%c075-10k-mix-%-b%/%' OR (job_id LIKE '/michaelryan/%nemotron%mix-mmlu%/%' AND job_id LIKE '%d1536%'))" 2>/dev/null | grep '^/michaelryan')"})
for j in $jobs; do
  j=${j%% *}
  short=$(echo $j | sed -E 's|/michaelryan/[^/]*-b-(r[0-9]+[a-z0-9]*)/curation-curation-|\1 |; s/_10k_mix_/ /; s/_clp_r100k20_lambda0p05-expFM_natural-/ /; s/_lambda0p01-expFM_natural-/ /; s/-L[0-9]+-B[0-9]+//; s/mmlu_social_sciences/soc/; s/mmlu_humanities/hum/; s/mmlu_stem/stem/')
  line=$(timeout 120 $IRIS job logs "$j" --tail --max-lines 200 --since-seconds 1800 --substring "Progress on:train" 2>/dev/null | tail -1)
  if [[ -z $line ]]; then echo "$short | no recent progress"; continue; fi
  echo "$line" | perl -ne 'if (/train ([\d.]+)(k?)it\/([\d.]+)(k?)it rate:([\d.]+)(s\/it|it\/s)/) { $c=$1*($2?1000:1); $t=$3*($4?1000:1); $r=$6 eq "s/it" ? $5 : 1/$5; printf "%s | %d/%d  %.2fs/it  ETA %.1fh\n", "'"$short"'", $c, $t, $r, ($t-$c)*$r/3600 }'
done
