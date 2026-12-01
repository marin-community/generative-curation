# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""How many documents of one grid corpus already carry another corpus's grid labels.

The grid label tables (``grid_corpora.TOPIC_ROOT``) keep each doc's ``native_id`` (the WARC-Record-ID for
the fastpipe trees) next to the content-hash ``id``. For a new corpus whose docs are a subset of an already
labelled one (``atlantic_cc_10k`` vs ``lpv11_fastpipe_v2_10k``), this counts the docs whose ``doc_id`` is in
the labelled corpus's topic table, overall and per crawl, so the choice between joining the existing labels
and re-labelling everything is made on numbers.

Run in the corpora's region (both live in us-east5)::

    uv run iris --config lib/iris/config/marin.yaml job run --no-wait --enable-extra-resources \\
        --cpu 8 --memory 14GB --disk 20GB --region us-east5 --priority interactive \\
        --job-name grid-label-overlap -- python -m experiments.fast_curation.grid_label_overlap \\
        --corpus atlantic_cc_10k --labelled lpv11_fastpipe_v2_10k --workers 8
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import logging
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath

from experiments.baseline_collection.grid_corpora import GRID_CORPORA, GRID_SUFFIX, TOPIC_ROOT

logger = logging.getLogger(__name__)

NATIVE_ID_FIELD = "native_id"


def _key(doc_id: str) -> int:
    """64-bit key of a WARC-Record-ID, so 80M labelled ids fit in a 640 MB array instead of a 10 GB set."""
    return int.from_bytes(hashlib.blake2b(doc_id.encode(), digest_size=8).digest(), "big")


def _topic_table_files(labelled: str) -> list[str]:
    region = GRID_CORPORA[labelled].region
    return sorted(
        str(p) for p in StoragePath(f"gs://marin-{region}/{TOPIC_ROOT}/{labelled}_{GRID_SUFFIX}/*.parquet").glob()
    )


def _native_keys(path: str) -> np.ndarray:
    with StoragePath(path).open("rb") as f:
        ids = pq.read_table(f, columns=[NATIVE_ID_FIELD]).column(0).to_pylist()
    return np.fromiter((_key(i) for i in ids), dtype=np.uint64, count=len(ids))


def _corpus_keys(path: str) -> tuple[np.ndarray, list[str]]:
    """``(doc keys, snapshots)`` for every record of one corpus shard."""
    keys: list[int] = []
    snapshots: list[str] = []
    with StoragePath(path).open("rb") as raw, gzip.open(raw, "rt", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            keys.append(_key(record["doc_id"]))
            snapshots.append(record["snapshot"])
    return np.asarray(keys, dtype=np.uint64), snapshots


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, help="GRID_CORPORA key of the corpus to check.")
    ap.add_argument("--labelled", required=True, help="GRID_CORPORA key whose topic table supplies the labels.")
    ap.add_argument("--output", help="Where to write the JSON report (default: stdout only).")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    corpus = GRID_CORPORA[args.corpus]
    shards = sorted(str(p) for p in StoragePath(f"{corpus.path}/*.jsonl.gz").glob())
    tables = _topic_table_files(args.labelled)
    logger.info("%d corpus shards, %d labelled topic tables", len(shards), len(tables))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("fork")) as pool:
        parts = []
        for n, keys in enumerate(pool.map(_native_keys, tables, chunksize=4)):
            parts.append(keys)
            if n % 500 == 0:
                logger.info("tables %d/%d", n, len(tables))
        labelled = np.unique(np.concatenate(parts))
        logger.info("%d distinct labelled ids", len(labelled))
        total = collections.Counter()
        covered = collections.Counter()
        for n, (keys, snapshots) in enumerate(pool.map(_corpus_keys, shards, chunksize=2)):
            hit = np.isin(keys, labelled, assume_unique=False)
            for snapshot, is_hit in zip(snapshots, hit.tolist(), strict=True):
                total[snapshot] += 1
                if is_hit:
                    covered[snapshot] += 1
            if n % 100 == 0:
                logger.info(
                    "shards %d/%d: %d docs, %d labelled", n, len(shards), sum(total.values()), sum(covered.values())
                )

    report = {
        "corpus": args.corpus,
        "labelled": args.labelled,
        "labelled_ids": len(labelled),
        "docs": sum(total.values()),
        "docs_with_labels": sum(covered.values()),
        "coverage": sum(covered.values()) / sum(total.values()),
        "by_snapshot": {s: {"docs": total[s], "with_labels": covered[s]} for s in sorted(total)},
    }
    print(json.dumps({k: v for k, v in report.items() if k != "by_snapshot"}, indent=1))
    if args.output:
        with StoragePath(args.output).open("w") as fh:
            json.dump(report, fh, indent=1)


if __name__ == "__main__":
    main()
