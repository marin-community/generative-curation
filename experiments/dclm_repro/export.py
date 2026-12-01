# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Export the DCLM-Baseline 400M-1x reproduction as flat JSONL shards in ``dclm_10k``'s record shape.

The final stage writes one small file per DCLM-Pool file (10,306 files under nested ``crawl=`` dirs, with
WARC metadata nested in each record). The 24x5 grid labels, tokenizes, and stores shards 1:1 and reads
top-level ``text``/``url``/id fields, so this rewrites the corpus into ``NUM_SHARDS`` shards of
``{text, url, warc_record_id, dclm_fasttext_score, dclm_language_score}`` -- the fields of ``dclm_10k``.
Each shard is uploaded whole on close, so an existing shard is complete and a rerun skips it::

    uv run iris --cluster marin job run --region us-central2 --cpu 4 --memory 8GB --disk 20GB \\
        --extra cpu --enable-extra-resources --max-retries 5 --no-wait --job-name dclm-repro-export -- \\
        python -m experiments.dclm_repro.export --output gs://marin-us-east1/documents/dclm_400m_1x_repro
"""

import argparse
import gzip
import json
import logging
from concurrent.futures import ProcessPoolExecutor

from rigging.filesystem.buckets import filesystem_for

from experiments.dclm_repro.dclm_runtime import QUALITY_SCORE_KEY
from experiments.dclm_repro.parity import LID_KEY, bare_uuid
from experiments.dclm_repro.quality import OUTPUT_ROOTS

logger = logging.getLogger(__name__)

NUM_SHARDS = 100
GZIP_LEVEL = 6


def shard_url(output: str, shard: int) -> str:
    return f"{output}/data-{shard:05d}-of-{NUM_SHARDS:05d}.jsonl.gz"


def flat_record(page: dict) -> dict:
    return {
        "text": page["text"],
        "url": page["url"],
        "warc_record_id": bare_uuid(page["metadata"]["WARC-Record-ID"]),
        "dclm_fasttext_score": page[QUALITY_SCORE_KEY],
        "dclm_language_score": page[LID_KEY],
    }


def write_shard(output: str, shard: int, inputs: list[str]) -> int:
    """Concatenate ``inputs`` (bucket paths) into one flat shard; returns its document count."""
    in_fs, _ = filesystem_for(f"gs://{inputs[0]}")
    out_fs, out_path = filesystem_for(shard_url(output, shard))
    docs = 0
    with out_fs.open(out_path, "wb") as raw, gzip.open(raw, "wt", compresslevel=GZIP_LEVEL) as out:
        for path in inputs:
            with in_fs.open(path, "rb") as f, gzip.open(f, "rt") as lines:
                for line in lines:
                    out.write(json.dumps(flat_record(json.loads(line))) + "\n")
                    docs += 1
    return docs


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, help="Directory for the flat shards.")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    in_fs, in_root = filesystem_for(f"{OUTPUT_ROOTS['bff']}/processed_data")
    inputs = sorted(in_fs.find(in_root))
    out_fs, _ = filesystem_for(args.output)
    todo = [s for s in range(NUM_SHARDS) if not out_fs.exists(filesystem_for(shard_url(args.output, s))[1])]
    logger.info("%d input files -> %d shards, %d to write", len(inputs), NUM_SHARDS, len(todo))
    docs = 0
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {s: pool.submit(write_shard, args.output, s, inputs[s::NUM_SHARDS]) for s in todo}
        for s, future in futures.items():
            docs += future.result()
            logger.info("shard %d written (%d docs so far)", s, docs)
    # The grid merge re-counts every document against the 7,121,733 of the quality stage.
    logger.info("EXPORT COMPLETE: %d shards at %s; %d docs written by this attempt", NUM_SHARDS, args.output, docs)


if __name__ == "__main__":
    main()
