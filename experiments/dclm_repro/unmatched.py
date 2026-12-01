# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Attribute ``dclm_10k`` documents absent from the DCLM-Pool input to their WARC files.

The public DCLM-Pool has no file for 58 of the 10,364 400M-1x WARCs. This finds every ``dclm_10k``
document whose WARC-Record-ID is in no pool file, looks up its WARC in the 10k WARC metadata, and splits
them into documents from WARCs without a pool file and documents missing from a pool file that exists.

Writes ``{ROOT}/compare/unmatched.json``::

    uv run iris --cluster marin job run --tpu v4-8 --preemptible --region us-central2 \\
        --enable-extra-resources --cpu 200 --memory 360GB --disk 80GB --max-retries 3 --no-wait \\
        --job-name dclm-repro-unmatched -- python -m experiments.dclm_repro.unmatched
"""

import argparse
import gzip
import json
import logging
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from rigging.filesystem.buckets import filesystem_for

from experiments.dclm_repro.heuristics import HEURISTICS
from experiments.dclm_repro.parity import DCLM_10K, DCLM_10K_SHARDS, bare_uuid
from experiments.dclm_repro.stage import ROOT

logger = logging.getLogger(__name__)

WARC_METADATA = "gs://marin-us-central2/metadata/dclm_400m_1x_10k_warc_metadata-79158f"
WARC_METADATA_SHARDS = 10_364
WARC_TO_POOL = re.compile(r"s3://commoncrawl/crawl-data/(CC-MAIN-[^/]+)/segments/([^/]+)/warc/(.+)\.warc\.gz$")
EXAMPLES = 20

_wanted: frozenset[str] = frozenset()


def _init(ids: frozenset[str]) -> None:
    global _wanted
    _wanted = ids


def _read_gz_lines(url: str) -> list[str]:
    fs, path = filesystem_for(url)
    return [line for line in gzip.decompress(fs.cat(path)).decode().split("\n") if line]


def _released_ids(shard: int) -> list[str]:
    return [json.loads(line)["warc_record_id"] for line in _read_gz_lines(f"{DCLM_10K}/data-{shard:05d}-of-{DCLM_10K_SHARDS:05d}.jsonl.gz")]


def _pool_ids_wanted(url: str) -> list[str]:
    return [i for i in (bare_uuid(line.strip()) for line in _read_gz_lines(url)) if i in _wanted]


def _warcs_of_wanted(shard: int) -> list[tuple[str, str]]:
    url = f"{WARC_METADATA}/data-{shard:05d}-of-{WARC_METADATA_SHARDS:05d}.jsonl.gz"
    records = (json.loads(line) for line in _read_gz_lines(url))
    return [(r["warc_record_id"], r["warc_file"]) for r in records if r["warc_record_id"] in _wanted]


def pool_shard(warc: str) -> str:
    """The pool file's shard name (``Stage.shard_name``) for a Common Crawl WARC path."""
    crawl, segment, name = WARC_TO_POOL.match(warc).groups()
    return f"crawl={crawl}/{segment}/{name}"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=128)
    args = parser.parse_args()

    with ProcessPoolExecutor(args.workers) as pool:
        released = frozenset(i for ids in pool.map(_released_ids, range(DCLM_10K_SHARDS)) for i in ids)
    logger.info("dclm_10k: %d docs", len(released))

    fs, root = filesystem_for(f"{HEURISTICS.root}/record_ids")
    record_id_files = [f"gs://{p}" for p in sorted(fs.find(root))]
    pool_files = {p[len("gs://") + len(root) + 1 :].removesuffix(".txt.gz") for p in record_id_files}
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(released,)) as pool:
        in_pool = {i for ids in pool.map(_pool_ids_wanted, record_id_files, chunksize=8) for i in ids}
    unmatched = released - in_pool
    logger.info("%d dclm_10k docs are in the pool input, %d are not", len(in_pool), len(unmatched))

    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(frozenset(unmatched),)) as pool:
        warc_of = dict(p for pairs in pool.map(_warcs_of_wanted, range(WARC_METADATA_SHARDS), chunksize=16) for p in pairs)
    per_warc = Counter(warc_of.values())
    without_pool_file = {w: n for w, n in per_warc.items() if pool_shard(w) not in pool_files}
    with_pool_file = {w: n for w, n in per_warc.items() if pool_shard(w) in pool_files}
    report = {
        "dclm_10k_docs": len(released),
        "unmatched_docs": len(unmatched),
        "unmatched_without_warc_metadata": len(unmatched - warc_of.keys()),
        "docs_in_warcs_without_pool_file": sum(without_pool_file.values()),
        "warcs_without_pool_file": len(without_pool_file),
        "docs_in_warcs_with_pool_file": sum(with_pool_file.values()),
        "warcs_with_pool_file": len(with_pool_file),
        "docs_per_warc_without_pool_file": dict(sorted(without_pool_file.items())),
        "top_warcs_with_pool_file": dict(Counter(with_pool_file).most_common(EXAMPLES)),
    }
    fs, path = filesystem_for(f"{ROOT}/compare/unmatched.json")
    with fs.open(path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Unmatched report: %s", json.dumps({k: v for k, v in report.items() if not k.startswith(("docs_per", "top_"))}, indent=2))


if __name__ == "__main__":
    main()
