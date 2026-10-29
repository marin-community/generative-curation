# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a small sample of the decontaminated 8M pool in the proposed release layout and upload it to S3.

For format feedback from the Common Crawl Foundation. The layout follows their requests: a version
number in the path, one prefix per crawl, and their column names (``record_id``, ``crawl``)::

    {S3_PREFIX}/v1.0/README.md
    {S3_PREFIX}/v1.0/parquet/crawl=CC-MAIN-2025-08/part-00000-of-00002.parquet
    {S3_PREFIX}/v1.0/jsonl/crawl=CC-MAIN-2025-08/part-00000-of-00002.jsonl.gz

Both formats hold the same documents. Three steps, so AWS credentials never leave the laptop:

1. ``build`` (in-region Iris job): writes the sample and ``manifest.json`` under ``STAGE``.
2. ``presign`` (on the laptop, logged in with ``aws login``): one pre-signed PUT URL per object,
   valid for ``PRESIGN_SECONDS``, written to ``STAGE/upload_urls.json``::

       uv run --with boto3 python -m experiments.fast_curation.ccf_format_sample presign

3. ``upload`` (in-region Iris job): streams each staged object from GCS to its pre-signed URL.
"""

import argparse
import gzip
import io
import json
import logging
import random
from collections import defaultdict

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from rigging.filesystem.storage_path import StoragePath

logger = logging.getLogger(__name__)

POOL = "gs://marin-us-central2/documents/baseline_lpv11_fastpipe_v2_1_fused_deduped/8582115warcs"
SOURCE = f"{POOL}/deduped_c075_decon"
STAGE = "gs://marin-us-central2/tmp/ttl=14d/ccf_format_sample"
S3_BUCKET = "commoncrawl"
S3_PREFIX = "projects/atlantic-cc-testing"
VERSION = "v1.0"
N_SOURCE_FILES = 40
DOCS_PER_CRAWL = 20_000
PARTS_PER_CRAWL = 2
SEED = 20261023
PRESIGN_SECONDS = 3 * 3600
CHARS_PER_TOKEN = 4.239

# Release column name -> working field name.
COLUMNS = {
    "record_id": "doc_id",
    "url": "url",
    "crawl": "snapshot",
    "warc_hash": "warc_hash",
    "text": "text",
    "fasttext_score": "fasttext_score",
    "pooled_prob": "pooled_prob",
    "modernbert_prob": "modernbert_prob",
    "exact_copies": "exact_copies",
    "fuzzy_cluster_size": "fuzzy_cluster_size",
}
SCHEMA = pa.schema(
    [
        ("record_id", pa.string()),
        ("url", pa.string()),
        ("crawl", pa.string()),
        ("warc_hash", pa.string()),
        ("text", pa.string()),
        ("fasttext_score", pa.float64()),
        ("pooled_prob", pa.float64()),
        ("modernbert_prob", pa.float64()),
        ("exact_copies", pa.int64()),
        ("fuzzy_cluster_size", pa.int64()),
    ]
)

README = """# Atlantic CC {version} (format sample)

A small sample of the dataset in the proposed release layout, for feedback on file naming, layout
and fields. It holds {sample_docs:,} documents from {n_crawls} crawls ({crawls}); the full release
covers every crawl the same way.

## Layout

```
{version}/README.md
{version}/parquet/crawl=<crawl>/part-NNNNN-of-MMMMM.parquet    # zstd Parquet (proposed primary format)
{version}/jsonl/crawl=<crawl>/part-NNNNN-of-MMMMM.jsonl.gz     # gzipped JSON Lines, same records
```

- `{version}` is the processing version. A new crawl processed with the same algorithm adds a
  `crawl=` prefix under the same version; an algorithm change is re-run over every crawl and
  published as a new version (`v2.0/`), leaving earlier versions unchanged.
- `crawl=<crawl>` is one prefix per Common Crawl crawl (Hive-style, so Spark, DuckDB and Arrow
  read `crawl` as a partition column). CC-NEWS is split by month (`CC-NEWS-YYYY-MM`).
- Part files are numbered within each crawl. In this sample they are small; release parts would
  be a few hundred MB each.

## Crawl prefixes and global dedup

Deduplication is global across all crawls, so each page is stored once. `crawl=X/` holds the
records whose kept copy came from crawl X, not every page crawl X contained; `exact_copies` records
how often the text appeared across crawls. A single crawl prefix is therefore a deduplicated slice
of the whole release, not a standalone copy of that crawl.

Updates would be append-only. A new crawl processed with the same algorithm is deduplicated against
everything already released (first copy seen wins), and only its new records are written under a
new `crawl=` prefix, as a minor version (`v1.1`). Existing files never change. Re-running the
whole pipeline with an improved algorithm produces a new major version (`v2.0/`).

## The full dataset

- Source: {n_warcs:,} Common Crawl WARC files from 125 CC-MAIN crawls (2013-20 to 2026-39),
  CC-NEWS and CC-SUPPLEMENTAL.
- {docs:,} documents, {chars_t:.1f}T characters, about {tokens_t:.1f}T Llama-3 tokens.

## How it was built

1. Extraction: resiliparse-rs main-content extraction to light Markdown (`#` headings, blank
   lines between paragraphs).
2. Quality filtering: a three-stage classifier cascade (fastText, a 90M pooled transformer, an
   Ettin-68M encoder) distilled from an LLM judge's keep/drop decisions. Scores are kept as fields.
3. Deduplication: exact dedup across all crawls, then MinHash near-duplicate clustering with a
   containment check, keeping one document per cluster.
4. Decontamination: Marin decontamination v4 (word 13-grams; a paragraph counts when at least half
   of its 13-grams, with at least two distinct phrases, match eval text) against the Artificial
   Analysis Intelligence Index benchmarks and the lm-eval-harness tasks in Marin's eval suite,
   including gsm8k. Removed {removed:,} documents (~0.02% of text).

## Fields

| Field | Type | Meaning |
|---|---|---|
| `record_id` | string | WARC-Record-ID (UUID) of the source record. |
| `url` | string | Source page URL. |
| `crawl` | string | Crawl: `CC-MAIN-YYYY-WW`, `CC-NEWS-YYYY-MM`, or the CC-SUPPLEMENTAL tag. |
| `warc_hash` | string | First 12 hex characters of sha256(WARC file path). |
| `text` | string | Extracted main text (light Markdown). |
| `fasttext_score` | float | Stage-1 quality classifier score (records below 0.0048 dropped). |
| `pooled_prob` | float | Stage-2 classifier probability (below 0.079 dropped; 0.8883 or above kept without stage 3). |
| `modernbert_prob` | float or null | Stage-3 probability (band kept at >= 0.4378); null if stage 2 kept it. |
| `exact_copies` | int | Exact copies of this text across all crawls before dedup, including itself. |
| `fuzzy_cluster_size` | int | Records in its near-duplicate component (1 = none; see note). |

Note: one giant chained component reports about 4.56 billion for `fuzzy_cluster_size`; that is not a
real duplicate count.

## Open questions

1. Format: Parquet, gzipped JSONL, or both?
2. Fields: keep all, or drop the internal ones (`warc_hash`, `pooled_prob`, `modernbert_prob`,
   `fuzzy_cluster_size`)?
3. Part size and naming: is `part-NNNNN-of-MMMMM` per crawl what you want?
"""


def _read_jsonl(path: str):
    with StoragePath(path).open("rb") as raw, gzip.open(raw, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def _pick_crawls(counts: dict[str, int]) -> list[str]:
    """Oldest and newest CC-MAIN, one in between, and a CC-NEWS month when the sample has one."""
    main = sorted(c for c in counts if c.startswith("CC-MAIN-"))
    news = sorted((c for c in counts if c.startswith("CC-NEWS")), key=counts.__getitem__, reverse=True)
    picked = [main[0], main[len(main) // 2], main[-1]]
    return picked + news[:1]


def _release_row(record: dict) -> dict:
    return {release: record.get(field) for release, field in COLUMNS.items()}


def build() -> None:
    files = sorted(str(m) for m in StoragePath(f"{SOURCE}/*.jsonl.gz").glob())
    picked_files = sorted(random.Random(SEED).sample(files, N_SOURCE_FILES))
    by_crawl: dict[str, list[dict]] = defaultdict(list)
    for path in picked_files:
        for record in _read_jsonl(path):
            by_crawl[record["snapshot"]].append(record)
    crawls = _pick_crawls({c: len(r) for c, r in by_crawl.items()})
    rng = random.Random(SEED)
    objects: list[str] = []
    sample_docs = 0
    for crawl in crawls:
        rows = [_release_row(r) for r in rng.sample(by_crawl[crawl], min(DOCS_PER_CRAWL, len(by_crawl[crawl])))]
        sample_docs += len(rows)
        for part in range(PARTS_PER_CRAWL):
            chunk = rows[part::PARTS_PER_CRAWL]
            stem = f"part-{part:05d}-of-{PARTS_PER_CRAWL:05d}"
            pq_key = f"{VERSION}/parquet/crawl={crawl}/{stem}.parquet"
            with StoragePath(f"{STAGE}/{pq_key}").open("wb") as fh:
                pq.write_table(pa.Table.from_pylist(chunk, schema=SCHEMA), fh, compression="zstd")
            buf = io.BytesIO()
            with gzip.open(buf, "wt", encoding="utf-8") as gz:
                for row in chunk:
                    gz.write(json.dumps(row, ensure_ascii=False) + "\n")
            jsonl_key = f"{VERSION}/jsonl/crawl={crawl}/{stem}.jsonl.gz"
            StoragePath(f"{STAGE}/{jsonl_key}").write_bytes(buf.getvalue())
            objects += [pq_key, jsonl_key]
        logger.info("%s: %d records", crawl, len(rows))
    with StoragePath(f"{POOL}/decon_v4/summary.json").open("r") as fh:
        summary = json.load(fh)
    readme = README.format(
        version=VERSION,
        sample_docs=sample_docs,
        n_crawls=len(crawls),
        crawls=", ".join(crawls),
        n_warcs=8_582_115,
        docs=summary["decon/docs_kept"],
        chars_t=summary["decon/chars_kept"] / 1e12,
        tokens_t=summary["decon/chars_kept"] / CHARS_PER_TOKEN / 1e12,
        removed=summary["decon/docs_removed"],
    )
    readme_key = f"{VERSION}/README.md"
    StoragePath(f"{STAGE}/{readme_key}").write_bytes(readme.encode())
    objects.append(readme_key)
    sizes = {o: StoragePath(f"{STAGE}/{o}").size() for o in objects}
    with StoragePath(f"{STAGE}/manifest.json").open("w") as fh:
        json.dump({"objects": sizes, "records": sample_docs, "crawls": crawls}, fh, indent=1)
    logger.info("staged %d objects, %.2f GB, %d records", len(objects), sum(sizes.values()) / 1e9, sample_docs)


def presign() -> None:
    import boto3  # noqa: PLC0415  # laptop-only step; boto3 is not a project dependency

    with StoragePath(f"{STAGE}/manifest.json").open("r") as fh:
        objects = json.load(fh)["objects"]
    s3 = boto3.client("s3")
    urls = {
        o: s3.generate_presigned_url(
            "put_object", Params={"Bucket": S3_BUCKET, "Key": f"{S3_PREFIX}/{o}"}, ExpiresIn=PRESIGN_SECONDS
        )
        for o in objects
    }
    with StoragePath(f"{STAGE}/upload_urls.json").open("w") as fh:
        json.dump(urls, fh)
    print(f"wrote {len(urls)} pre-signed PUT URLs (valid {PRESIGN_SECONDS // 3600} h) to {STAGE}/upload_urls.json")


def upload() -> None:
    with StoragePath(f"{STAGE}/upload_urls.json").open("r") as fh:
        urls = json.load(fh)
    for obj, url in urls.items():
        data = StoragePath(f"{STAGE}/{obj}").read_bytes()
        requests.put(url, data=data, timeout=600).raise_for_status()
        logger.info("uploaded %s (%.1f MB)", obj, len(data) / 1e6)
    logger.info("uploaded %d objects to s3://%s/%s/", len(urls), S3_BUCKET, S3_PREFIX)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["build", "presign", "upload"])
    {"build": build, "presign": presign, "upload": upload}[ap.parse_args().step]()


if __name__ == "__main__":
    main()
