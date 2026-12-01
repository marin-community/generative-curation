# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 2 of the Nemotron-CC reproduction, per WARC: English selection, text cleaning, dedup keys.

From one variant's ``docs.jsonl.gz``, keeps documents fastText scores English at >= 0.3 and cleans their
text with NeMo Curator's Nemotron-CC cleaning (``#517``, "improved cleaning methods from Nemotron-CC"):
``UnicodeReformatter`` (ftfy; already applied by the extraction runner with the pinned environment's ftfy,
``text_ftfy``), then ``NewlineNormalizer`` (3+ newlines -> 2), then ``UrlRemover``. On the
smoke WARC this order reproduces the released text exactly for 56% of documents, and nearly every remaining
difference is a deleted span of >= 100 bytes (exact-substring dedup). Documents left empty are dropped.

Each kept document gets the keys of the global dedup stage (``dedup.py``): the MD5 of its text (NeMo
Curator's ``ExactDuplicates``) and its MinHash LSH buckets with NVIDIA's tutorial parameters (character
24-grams, 20 bands x 13 hashes, seed 10), computed by dupekit on the raw cleaned text as NeMo Curator does.

Output: ``{ROOT}/prepared/<variant>/<warc key>.parquet`` with ``id, url, text, md5, band00..band19`` (one
uint64 LSH bucket per band, as separate columns so the global stage can read one band at a time).
"""

import argparse
import gzip
import hashlib
import json
import logging
import re
from concurrent.futures import ProcessPoolExecutor, as_completed

import dupekit
import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for

from experiments.fineweb_repro.base import pilot_selection, warc_key, warc_paths
from experiments.nemotron_repro.extract import ROOT, completed

logger = logging.getLogger(__name__)

LANGID_CUTOFF = 0.3
URL_REGEX = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
THREE_OR_MORE_NEWLINES_REGEX = re.compile(r"(\n){3,}")
THREE_OR_MORE_WINDOWS_NEWLINES_REGEX = re.compile(r"(\r\n){3,}")
MINHASH_PERMS = 260
MINHASH_BANDS = 20
MINHASH_NGRAM = 24
MINHASH_SEED = 10


def clean(text: str) -> str:
    """NewlineNormalizer, then UrlRemover (NeMo Curator ``modifiers``), on ftfy-fixed text."""
    text = THREE_OR_MORE_NEWLINES_REGEX.sub("\n\n", text)
    text = THREE_OR_MORE_WINDOWS_NEWLINES_REGEX.sub("\r\n\r\n", text)
    return URL_REGEX.sub("", text)


def band_column(band: int) -> str:
    return f"band{band:02d}"


def prepared_url(variant: str, warc_path: str) -> str:
    return f"{ROOT}/prepared/{variant}/{warc_key(warc_path)}.parquet"


def prepare_warc(variant: str, warc_path: str) -> dict:
    fs, path = filesystem_for(f"{ROOT}/extract/{variant}/{warc_key(warc_path)}/docs.jsonl.gz")
    ids, urls, texts = [], [], []
    with fs.open(path, "rb") as f, gzip.open(f, "rt", encoding="utf-8") as g:
        for line in g:
            doc = json.loads(line)
            if doc["lid_score"] < LANGID_CUTOFF:
                continue
            text = clean(doc.get("text_ftfy", doc["text"]))
            if not text:
                continue
            ids.append(doc["warc_record_id"])
            urls.append(doc["url"])
            texts.append(text)
    batch = pa.RecordBatch.from_pydict({"id": ids, "text": texts})
    buckets = dupekit.transform(
        batch,
        [
            dupekit.Transformation.MinHash(
                input_col="text", output_col="signature", num_perms=MINHASH_PERMS, ngram_size=MINHASH_NGRAM, seed=MINHASH_SEED
            ),
            dupekit.Transformation.MinHashLSH(input_col="signature", output_col="buckets", num_bands=MINHASH_BANDS),
            dupekit.Transformation.SelectColumns(columns=["buckets"]),
        ],
    )["buckets"]
    bands = buckets.flatten().to_numpy().reshape(len(ids), MINHASH_BANDS)
    table = pa.table(
        {
            "id": ids,
            "url": urls,
            "text": texts,
            "md5": pa.array([hashlib.md5(t.encode("utf-8")).digest() for t in texts], pa.binary(16)),
            **{band_column(b): bands[:, b] for b in range(MINHASH_BANDS)},
        }
    )
    out_fs, out_path = filesystem_for(prepared_url(variant, warc_path))
    with out_fs.open(out_path, "wb") as f:
        pq.write_table(table, f, compression="zstd")
    return {"warc": warc_path, "docs": len(ids), "bytes": sum(len(t.encode("utf-8")) for t in texts)}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="s2408")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()

    warcs = (pilot_selection(warc_paths()) if args.pilot else warc_paths())[args.shard :: args.num_shards]
    extracted = completed(args.variant)
    ready = [w for w in warcs if warc_key(w) in extracted]
    fs, _ = filesystem_for(ROOT)
    todo = [w for w in ready if not fs.exists(filesystem_for(prepared_url(args.variant, w))[1])]
    logger.info("%d WARCs, %d extracted, %d to prepare", len(warcs), len(ready), len(todo))
    totals = {"docs": 0, "bytes": 0}
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(prepare_warc, args.variant, w) for w in todo]
        for done, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            totals["docs"] += result["docs"]
            totals["bytes"] += result["bytes"]
            if done % 20 == 0 or done == len(todo):
                logger.info("[%d/%d] %s", done, len(todo), totals)


if __name__ == "__main__":
    main()
