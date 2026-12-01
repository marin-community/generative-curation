# FineWeb / FineWeb-Edu 400M-1x reproduction: unconfirmed design choices

Choices that the released code (datatrove `examples/fineweb.py`, the classifier repo's `run_edu_bert.py`) and
the FineWeb papers and dataset cards do not pin down. Each one is our best reconstruction. Evidence comes from the 40-WARC
pilot (8 dumps x 5 WARCs, 176,074 released FineWeb v1.4.0 documents) unless noted.

Input: the 10,364 WARCs of DCLM's `data/competition_pools/raw_warcs/400m-1x.txt` (commit 361714b), the same paths as
`experiments/distill/dclm_400m_1x.txt`. Raw WARCs are streamed from `data.commoncrawl.org`.

## Release target

| Choice | What we did | Evidence / why not confirmed |
|---|---|---|
| FineWeb version to match | v1.4.0 (HF branch `v1.4.0` = `main`, commit 9bb295dd). This is what `fineweb_cc_10k` holds. | The v1.3.0 cease-and-desist (C&D) domain removals can't be reproduced, so the release ⊂ our output on those domains. |
| FineWeb-Edu version to match | Not knowable. `fineweb_edu_10k` came from a GCS copy whose revision was never recorded. | Edu parity is measured against that copy. |

## Base processing (stages 1-8, per WARC)

| Choice | What we did | Evidence / why not confirmed |
|---|---|---|
| datatrove code | v0.2.0 (6d06210, 2024-04-22, the first tag containing `examples/fineweb.py`) with **one file swapped**: `GopherQualityFilter` taken from b6cd366 (2024-03-20, the parent of #133). | #133 (2024-03-22) changed the alpha-word rule's denominator from non-punctuation words to all nltk tokens. On the *released* text, v0.2.0's rule rejects 10-15% of documents in every pilot dump; the pre-#133 rule rejects 0.01-0.02%. Pilot recall goes from 85.0% to 98.84%. HF's internal commit(s) are unknown. |
| C4 filter version | v0.2.0 (has `filter_no_terminal_punct`, which the recipe needs; it only exists from #124, 2024-03-20 on). | This mixes post-#124 C4 with pre-#133 Gopher, which no single public commit has. It is consistent with HF upstreaming internal code at different times. |
| FineWebQualityFilter | v0.2.0's (2aa32d4, published 2024-04-20). | It was internal before then. About 0.4% of released docs fail it here (char_dup 375, short_line 198, line_punct 74 of 176k), which suggests HF's internal version differed slightly. |
| trafilatura and its dependencies | Every dependency resolved as of **2024-01-20** (`uv --exclude-newer`): trafilatura 1.6.4, lxml 4.9.4, htmldate 1.7.0, courlan 0.9.5, justext 3.0.0, nltk 3.8.1, numpy 1.26.3, tldextract 5.1.1. | Sweep of snapshots: 1.6.4 (98.84% recall / 95.45% exact text), 1.7.0 (98.80 / 95.37), 1.8.0 (98.57 / 94.52), 1.8.1 release day (80.1 / 76.6 with v0.2.0 Gopher). 1.6.4 is best or tied in all 8 pilot dumps (2013-2022). The real versions, possibly varying by dump, are unknown. |
| Python | 3.10 (datatrove's minimum). | Unknown. |
| Extraction timeout | **Not applied.** Per-document extraction time is logged instead. | Released documents include ~5.9% that take >0.1 s on our hardware. Applying the cutoff post hoc gives 93.05% recall; running datatrove's 0.1 s timeout as-is gives 67.1% (the 1.8.1 environment). The timeout is hardware-dependent and HF's hardware is unknown. |
| libmagic (records without `WARC-Identified-Payload-Type`, older crawls) | `file` 5.41 built from source (sha matches Ubuntu 22.04's orig tarball). The worker image has none. | HF's OS and libmagic version are unknown. Older dumps (2013-2016) recall 98.1-98.5% vs 99.2-99.3% for newer ones. libmagic is one candidate. |
| Public suffix list | tldextract's bundled snapshot, not the live fetch `TLDExtract()` does by default. | 914 released documents (0.52%) are dropped by the URL domain blocklist, whose files have not changed since 2023-12. PSL differences are the likely cause. Unconfirmed. |
| nltk punkt | `nltk.download("punkt")`. | `punkt.zip` unchanged since 2022, so very likely identical. |
| lid.176.bin | sha256-pinned fastText model from fbaipublicfiles. | Same model. Language-score parity check pending (sidecar re-read). |

## Dedup, token counts, PII (stages 9-10, per dump)

| Choice | What we did | Evidence / why not confirmed |
|---|---|---|
| Dedup scope | MinHash per dump over **our** WARCs of that dump (~0.15-0.5% of the dump). | FineWeb deduplicated each full dump; that is not reproducible on a subset. The output is therefore larger than the release (pre-dedup we keep 2.1x the released documents). |
| Dedup code | datatrove v0.2.0 MinHash (5-grams, 14x8, 64-bit, seed 1), with the example's stage configs; buckets run 14 tasks instead of 14x50 (same pairs). | #133 also changed MinHash text normalization. Whether HF's dedup used pre- or post-#133 code is unknown. v1.1.0 re-processed 2021-49..2023-40 "for a dedup bug" (fix not described). |
| Cluster member kept | Document ids follow the example's task layout: the `i`-th WARC of the dump's sorted `warc.paths.gz` went to base task `i % 8000`, and base file `b` to MinHash task `b % 1000` (datatrove's `files[rank::world_size]` sharding). We run 1,000 signature/filter tasks over 1,000 input files laid out that way, so our documents keep HF's relative `(task, index)` order. | Assumes HF ran the example's task counts and that the S3 listing equals `warc.paths.gz`. The kept member can still differ, because HF's clusters include documents from WARCs outside our subset, and union-find roots depend on every pair. |
| PII replacement values | datatrove `PIIFormatter` (cycles through fixed replacements in processing order). | Replacement values depend on order, so comparisons mask emails and IPs on both sides. |
| `token_count` | datatrove v0.2.0 `TokensCounter` (gpt2, pre-PII). | On 160,146 kept documents whose text is byte-identical to the release (so PII replaced nothing), the released `token_count` equals the gpt2 count of that text for only 89.9%. The rest are always *larger* (+2 to +5 or more). Counting our pre-C4 text matches less often (59.9%), so HF did not count before the C4 filter. The likely cause is a different counter or tokenizer in HF's internal run. Metadata only: it does not affect selection, and training uses llama3. `token_count_probe.py`. |

## FineWeb-Edu

| Choice | What we did | Evidence / why not confirmed |
|---|---|---|
| Classifier | `HuggingFaceFW/fineweb-edu-classifier` at 284663cb (latest; later commits are metadata only). | Weights believed unchanged since the 2024-06-02 release. Not byte-verified against the release commit. |
| Scoring code | `compute_scores` from the classifier repo's `src/run_edu_bert.py`, verbatim (bf16, batch 512, `padding="longest"`, truncation 512, `int_score = int(round(clip(score, 0, 5)))`). | Only the I/O and device differ. |
| Library versions | torch 2.3.0, transformers 4.41.2, tokenizers 0.19.1 (resolved as of 2024-06-02). | Unknown. |
| Device | TPU v4 via torch_xla 2.3.0 (HF used CUDA). | Mean \|Δscore\| 0.009 vs released; int_score agreement 99.6%. Two-sided selection over released FineWeb: precision 98.6%, recall 99.9%. HF's released scores are bf16-quantized and Python's `round(2.5) == 2`; all disagreements lie within ±0.01 of 2.5, and no cutoff does better. |
| Batch composition | Our file order. | `padding="longest"` makes bf16 outputs depend slightly on batch-mates. HF's order is unknown. |
| What gets scored | Our deduplicated + PII'd FineWeb reproduction (as HF scored FineWeb). Threshold 3 (FineWeb-Edu) and 2 (fineweb-edu-score-2). | The thresholds are documented; no extra dedup, also as documented. |
