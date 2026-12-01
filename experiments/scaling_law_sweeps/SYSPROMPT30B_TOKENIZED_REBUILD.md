# Rebuilding the system-prompt tokenized caches

Written 2026-11-02 before `gs://marin-*/tokenized/` was wiped. Code at commit `eef2f94f0d`.
Every cache below is a deterministic tokenization of source JSONL that lives outside `tokenized/`,
so none were copied. The machine-readable list (source, field, expected counts) and every cache's
`.stats.json` are in `gs://marin-us-central1/sysprompt_pretrain/dclm30b/tokenized_rebuild/`.

## How to rebuild one cache

Run in us-central1 (sources and training live there). One CPU job per tag; it writes
`gs://marin-us-central1/tokenized/sysprompt30b_<tag>_<arm>-<cache_tag>`:

```
uv run --no-sync iris --cluster marin job run --no-wait --region us-central1 --cpu 8 --memory 14GB \
    --enable-extra-resources --priority interactive --extra cpu --job-name tokenize-sp30b-<tag> \
    -e WANDB_API_KEY $WANDB_API_KEY -e HF_TOKEN $HF_TOKEN -e MARIN_PREFIX gs://marin-us-central1 \
    -- python -m experiments.scaling_law_sweeps.tokenize_sysprompt30b --tag <tag> --arms <arms> --cache-tag v1
```

Then compare `train/.stats.json` with the expected counts below. Matching `total_tokens` and
`total_elements` means the rebuild is byte-for-byte the same tokenization (same tokenizer, same
long-string chunking). The method registrations in `curation_plan.py` already point at these names,
so nothing else changes. If a source folder is ever missing, re-run
`build_sysprompt30b_dataset.py emit` with the arguments in that tag's `build/<tag>/manifest.json`
(and `build_sysprompt30b_masked.py --tag 447m_9e18` for the AM arm) first.

Arms: A sysprompt, B token-matched, C doc-matched, D mix50, AM sysprompt with prompt-masked loss,
AH/CT cooldown head (first 80% of shards, prompted) and tail (last 20%, bare).

## Caches

| cache | expected tokens | docs | rebuild |
|---|---|---|---|
| `sysprompt30b_210m_3e18_A-v1` | 3,027,332,255 | 2,328,967 | `--tag 210m_3e18 --arms A --cache-tag v1` |
| `sysprompt30b_210m_3e18_B-v1` | 3,029,722,065 | 2,370,967 | `--tag 210m_3e18 --arms B --cache-tag v1` |
| `sysprompt30b_210m_3e18_C-v1` | 2,978,601,589 | 2,328,967 | `--tag 210m_3e18 --arms C --cache-tag v1` |
| `sysprompt30b_210m_3e18_D-v1` | 3,002,996,400 | 2,328,967 | `--tag 210m_3e18 --arms D --cache-tag v1` |
| `sysprompt30b_358m_9e18_A-v1` | 4,707,303,084 | 3,650,241 | `--tag 358m_9e18 --arms A --cache-tag v1` |
| `sysprompt30b_358m_9e18_B-v1` | 4,708,573,974 | 3,712,241 | `--tag 358m_9e18 --arms B --cache-tag v1` |
| `sysprompt30b_358m_9e18_C-v1` | 4,630,912,721 | 3,650,241 | `--tag 358m_9e18 --arms C --cache-tag v1` |
| `sysprompt30b_358m_9e18_D-v1` | 4,669,153,379 | 3,650,241 | `--tag 358m_9e18 --arms D --cache-tag v1` |
| `sysprompt30b_447m_1p8e19_A-v1` | 7,279,537,958 | 5,709,553 | `--tag 447m_1p8e19 --arms A --cache-tag v1` |
| `sysprompt30b_447m_1p8e19_B-v1` | 7,282,910,213 | 5,805,553 | `--tag 447m_1p8e19 --arms B --cache-tag v1` |
| `sysprompt30b_447m_1p8e19_C-v1` | 7,159,996,938 | 5,709,553 | `--tag 447m_1p8e19 --arms C --cache-tag v1` |
| `sysprompt30b_447m_1p8e19_D-v1` | 7,219,830,074 | 5,709,553 | `--tag 447m_1p8e19 --arms D --cache-tag v1` |
| `sysprompt30b_447m_9e18_A-v1` | 3,658,826,002 | 2,812,816 | `--tag 447m_9e18 --arms A --cache-tag v1` |
| `sysprompt30b_447m_9e18_AH-v1` | 2,929,490,568 | 2,253,272 | `--tag 447m_9e18 --arms AH --cache-tag v1` |
| `sysprompt30b_447m_9e18_AM-v1` | 3,658,801,976 | 2,812,816 | `--tag 447m_9e18 --arms AM --cache-tag v1` |
| `sysprompt30b_447m_9e18_C-v1` | 3,599,978,614 | 2,812,816 | `--tag 447m_9e18 --arms C --cache-tag v1` |
| `sysprompt30b_447m_9e18_CT-v1` | 717,637,526 | 559,544 | `--tag 447m_9e18 --arms CT --cache-tag v1` |
| `sysprompt30b_447m_9e18_D-v1` | 3,629,444,380 | 2,812,816 | `--tag 447m_9e18 --arms D --cache-tag v1` |
| `sysprompt30b_669m_3e19_A-v1` | 7,721,753,037 | 6,047,685 | `--tag 669m_3e19 --arms A --cache-tag v1` |
| `sysprompt30b_669m_3e19_B-v1` | 7,723,866,931 | 6,147,685 | `--tag 669m_3e19 --arms B --cache-tag v1` |
| `sysprompt30b_669m_3e19_C-v1` | 7,595,137,729 | 6,047,685 | `--tag 669m_3e19 --arms C --cache-tag v1` |
| `sysprompt30b_669m_3e19_D-v1` | 7,658,511,785 | 6,047,685 | `--tag 669m_3e19 --arms D --cache-tag v1` |
| `sysprompt30b_998m_4p8e19_A-v1` | 7,905,700,747 | 6,202,688 | `--tag 998m_4p8e19 --arms A --cache-tag v1` |
| `sysprompt30b_998m_4p8e19_C-v1` | 7,775,833,179 | 6,202,688 | `--tag 998m_4p8e19 --arms C --cache-tag v1` |
| `sysprompt30b_998m_4p8e19_D-v1` | 7,840,834,138 | 6,202,688 | `--tag 998m_4p8e19 --arms D --cache-tag v1` |
| `sysprompt30b_998m_9e19_A-94f799` | 14,810,496,434 | 11,673,678 | legacy executor hash name: rebuild with --cache-tag v1 and re-register; content identical |
| `sysprompt30b_998m_9e19_B-64d3a5` | 14,815,377,151 | 11,861,678 | legacy executor hash name: rebuild with --cache-tag v1 and re-register; content identical |
| `sysprompt30b_998m_9e19_C-c94a3d` | 14,565,835,827 | 11,673,678 | legacy executor hash name: rebuild with --cache-tag v1 and re-register; content identical |
| `sysprompt30b_998m_9e19_D-mix50v1` | 14,688,250,300 | 11,673,678 | `--tag 998m_9e19 --arms D --cache-tag mix50v1` |
| `sysprompt30b_full_labeled_A-v1` | 16,435,138,759 | 12,982,795 | `--tag full_labeled --arms A --cache-tag v1` |
| `sysprompt30b_full_labeled_C-v1` | 16,162,997,434 | 12,982,795 | `--tag full_labeled --arms C --cache-tag v1` |
| `sysprompt30b_full_labeled_D-v1` | 16,299,152,764 | 12,982,795 | `--tag full_labeled --arms D --cache-tag v1` |
| `sysprompt_dclm_qfull1-0ba2ee` | 7,818,175,437 | 5,918,974 | experiments/scaling_law_sweeps/tokenize_sysprompt_dclm.py (us-east5); see that script's docstring |

Rebuild cost: CPU only, roughly 30-60 minutes per tag for all arms (the full labeled pool, the largest,
took about 2.5 hours including its emit). Total size if everything were rebuilt: about 248B tokens,
roughly 530 GB at the observed 2.1 bytes per token.

The four `998m_9e19` caches carry older executor-hash names (`-94f799`, `-64d3a5`, `-c94a3d`) or
`-mix50v1`. Rebuild them with `--cache-tag v1` and update the four `_D_OBS_DEFAULTS` /
`METHODS` entries in `curation_plan.py` to the new names. They were tokenized by the older executor
path, so the new path may differ by a few thousand tokens (it splits documents over 10k characters
before encoding); register the rebuilt counts rather than the old ones.
