# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Export the organic Nemotron-CC reproduction as flat JSONL shards for the 24x5 quality x domain grid.

``labels.py`` writes one file per WARC (``{ROOT}/final/<variant>/organic/<dump>/<segment>/<stem>.jsonl.gz``,
~10k files of a few thousand documents). The grid labels, tokenizes and stores shards 1:1 and reads top-level
``text``/``url``/``id``, so this concatenates each dump's WARC files (sorted) into shards of at most
``DOCS_PER_SHARD`` documents named ``data-<dump>-<part>.jsonl.gz`` (the shape of the FineWeb repro's grid
export), keeping the Nemotron quality ``label`` for provenance. Document order is preserved. A dump is finished
when its ``_done/<dump>.json`` marker exists, so a rerun skips it; an unfinished dump is rewritten from its
first part. Run in us-central2 (where the organic files live), writing to the grid's region::

    uv run iris --cluster marin job run --region us-central2 --cpu 16 --memory 48GB --extra cpu \\
        --enable-extra-resources --max-retries 5 --no-wait -e MARIN_MIRROR_BUDGET_GB 60 \\
        --job-name nemotron-repro-grid-export -- python -m experiments.nemotron_repro.export_grid \\
            --output gs://marin-us-central1/documents/nemotron_400m_1x_repro/grid_flat
"""

import argparse
import gzip
import json
import logging
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor

from rigging.filesystem.buckets import filesystem_for

from experiments.nemotron_repro.extract import ROOT

logger = logging.getLogger(__name__)

VARIANT = "s2408"
# Organic documents in the tokenized nemotron_400m_1x_repro_org cache (train/.stats.json total_elements).
EXPECTED_DOCS = 86_364_938
DOCS_PER_SHARD = 65_536
# Level 1 is ~4x faster than the default 6 and only ~20% larger; the shards are re-read a handful of times.
GZIP_LEVEL = 1
KEPT_FIELDS = ("text", "id", "url", "label")


def shard_url(output: str, dump: str, part: int) -> str:
    return f"{output}/data-{dump}-{part:04d}.jsonl.gz"


def done_url(output: str, dump: str) -> str:
    return f"{output}/_done/{dump}.json"


def records(files: list[str]) -> Iterator[str]:
    """Flat JSON lines of every document in ``files``, in order."""
    fs, _ = filesystem_for(f"gs://{files[0]}")
    for path in files:
        with fs.open(path, "rb") as f, gzip.open(f, "rt", encoding="utf-8") as lines:
            for line in lines:
                doc = json.loads(line)
                yield json.dumps({k: doc[k] for k in KEPT_FIELDS}, ensure_ascii=False)


def write_shard(output: str, dump: str, part: int, lines: list[str]) -> None:
    out_fs, out_path = filesystem_for(shard_url(output, dump, part))
    with out_fs.open(out_path, "wb") as raw, gzip.open(raw, "wt", encoding="utf-8", compresslevel=GZIP_LEVEL) as out:
        for line in lines:
            out.write(line + "\n")


def export_dump(files: list[str], output: str, dump: str) -> dict:
    """Pack one dump's WARC files into flat shards; returns ``{"dump", "docs", "shards"}`` and writes the marker."""
    docs = shards = 0
    pending: list[str] = []
    for line in records(files):
        pending.append(line)
        if len(pending) == DOCS_PER_SHARD:
            write_shard(output, dump, shards, pending)
            docs, shards, pending = docs + len(pending), shards + 1, []
    if pending:
        write_shard(output, dump, shards, pending)
        docs, shards = docs + len(pending), shards + 1
    if not docs:
        raise ValueError(f"dump {dump} holds no documents")
    summary = {"dump": dump, "docs": docs, "shards": shards, "warcs": len(files)}
    out_fs, marker = filesystem_for(done_url(output, dump))
    with out_fs.open(marker, "w") as f:
        json.dump(summary, f)
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, help="Directory for the flat shards.")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    in_fs, in_root = filesystem_for(f"{ROOT}/final/{VARIANT}/organic")
    by_dump: dict[str, list[str]] = defaultdict(list)
    for path in sorted(in_fs.glob(f"{in_root}/**/*.jsonl.gz")):
        by_dump[path[len(in_root) + 1 :].split("/")[0]].append(path)
    out_fs, out_root = filesystem_for(args.output)
    done = {p.rsplit("/", 1)[-1].removesuffix(".json") for p in out_fs.glob(f"{out_root}/_done/*.json")}
    todo = [d for d in sorted(by_dump) if d not in done]
    logger.info("%d WARC files in %d dumps, %d dumps to export -> %s",
                sum(map(len, by_dump.values())), len(by_dump), len(todo), args.output)  # fmt: skip
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(export_dump, by_dump[d], args.output, d) for d in todo]
        for future in futures:
            logger.info("exported %s", future.result())

    summaries = []
    for dump in sorted(by_dump):
        with out_fs.open(filesystem_for(done_url(args.output, dump))[1], "r") as f:
            summaries.append(json.load(f))
    total = sum(s["docs"] for s in summaries)
    shards = sum(s["shards"] for s in summaries)
    listed = len(out_fs.glob(f"{out_root}/*.jsonl.gz"))
    if total != EXPECTED_DOCS or listed != shards:
        raise RuntimeError(f"exported {total} docs in {shards} shards ({listed} listed); expected {EXPECTED_DOCS} docs")
    logger.info("EXPORT COMPLETE: %d docs in %d shards at %s", total, shards, args.output)


if __name__ == "__main__":
    main()
