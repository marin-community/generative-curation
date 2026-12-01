# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Export the FineWeb / FineWeb-Edu reproduction as flat JSONL shards for the 24x5 quality x domain grid.

The final stages write one large file per dump (``{ROOT}/<stage>/<variant>/<dump>/00000.jsonl.gz``, 89 files of
up to ~1.4 GB), with ``url`` and the other WARC fields nested under ``metadata``. The grid labels, tokenizes and
stores shards 1:1 and reads top-level ``text``/``url``/``id``, and a label task holds a whole shard in memory, so
this rewrites each dump into shards of at most ``DOCS_PER_SHARD`` documents named
``data-<dump>-<part>.jsonl.gz``, with ``metadata`` flattened into the record (the shape of ``fineweb_cc_10k``;
the per-document extraction timing is dropped). Document order is preserved. A dump is finished when its
``_done/<dump>.json`` marker exists, so a rerun skips it; an unfinished dump is rewritten from its first part::

    uv run iris --cluster marin job run --region us-central2 --cpu 16 --memory 48GB --extra cpu \\
        --enable-extra-resources --max-retries 5 --no-wait --job-name fineweb-repro-grid-export -- \\
        python -m experiments.fineweb_repro.export_grid --corpus fineweb \\
            --output gs://marin-us-central1/documents/fineweb_400m_1x_repro/grid_flat
"""

import argparse
import gzip
import itertools
import json
import logging
from concurrent.futures import ProcessPoolExecutor

from rigging.filesystem.buckets import filesystem_for

from experiments.fineweb_repro.base import ROOT, SUCCESS

logger = logging.getLogger(__name__)

VARIANT = "t164_pre133"
# Final stage directory and post-dedup document count of each corpus (68.9M FineWeb, 3.83M FineWeb-Edu).
STAGES = {"fineweb": "final", "edu": "edu_final"}
EXPECTED_DOCS = {"fineweb": 68_911_557, "edu": 3_828_939}
DOCS_PER_SHARD = 65_536
# Level 1 is ~4x faster than the default 6 and only ~20% larger; the shards are re-read a handful of times.
GZIP_LEVEL = 1
DROPPED_METADATA = ("extraction_secs",)


def flat_record(doc: dict) -> dict:
    meta = {k: v for k, v in doc["metadata"].items() if k not in DROPPED_METADATA}
    return {"text": doc["text"], "id": doc["id"], **meta}


def shard_url(output: str, dump: str, part: int) -> str:
    return f"{output}/data-{dump}-{part:04d}.jsonl.gz"


def done_url(output: str, dump: str) -> str:
    return f"{output}/_done/{dump}.json"


def export_dump(input_url: str, output: str, dump: str) -> dict:
    """Split one dump's file into flat shards; returns ``{"dump", "docs", "shards"}`` and writes the done marker."""
    in_fs, in_path = filesystem_for(input_url)
    out_fs, _ = filesystem_for(output)
    docs = shards = 0
    with in_fs.open(in_path, "rb") as f, gzip.open(f, "rt", encoding="utf-8") as lines:
        while chunk := list(itertools.islice(lines, DOCS_PER_SHARD)):
            out_path = filesystem_for(shard_url(output, dump, shards))[1]
            with (
                out_fs.open(out_path, "wb") as raw,
                gzip.open(raw, "wt", encoding="utf-8", compresslevel=GZIP_LEVEL) as out,
            ):
                for line in chunk:
                    out.write(json.dumps(flat_record(json.loads(line)), ensure_ascii=False) + "\n")
            docs += len(chunk)
            shards += 1
    if not docs:
        raise ValueError(f"{input_url} holds no documents")
    summary = {"dump": dump, "docs": docs, "shards": shards}
    with out_fs.open(filesystem_for(done_url(output, dump))[1], "w") as marker:
        json.dump(summary, marker)
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", required=True, choices=sorted(STAGES))
    parser.add_argument("--output", required=True, help="Directory for the flat shards.")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    stage_root = f"{ROOT}/{STAGES[args.corpus]}/{VARIANT}"
    in_fs, in_root = filesystem_for(stage_root)
    dumps = sorted(p.split("/")[-2] for p in in_fs.glob(f"{in_root}/*/{SUCCESS}"))
    out_fs, out_root = filesystem_for(args.output)
    done = {p.rsplit("/", 1)[-1].removesuffix(".json") for p in out_fs.glob(f"{out_root}/_done/*.json")}
    todo = [d for d in dumps if d not in done]
    logger.info("%s: %d dumps, %d to export -> %s", args.corpus, len(dumps), len(todo), args.output)
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(export_dump, f"{stage_root}/{d}/00000.jsonl.gz", args.output, d) for d in todo]
        for future in futures:
            logger.info("exported %s", future.result())

    summaries = []
    for dump in dumps:
        with out_fs.open(filesystem_for(done_url(args.output, dump))[1], "r") as f:
            summaries.append(json.load(f))
    total = sum(s["docs"] for s in summaries)
    shards = sum(s["shards"] for s in summaries)
    listed = len(out_fs.glob(f"{out_root}/*.jsonl.gz"))
    if total != EXPECTED_DOCS[args.corpus] or listed != shards:
        raise RuntimeError(
            f"{args.corpus}: exported {total} docs in {shards} shards ({listed} listed); "
            f"expected {EXPECTED_DOCS[args.corpus]} docs"
        )
    logger.info("EXPORT COMPLETE: %s %d docs in %d shards at %s", args.corpus, total, shards, args.output)


if __name__ == "__main__":
    main()
