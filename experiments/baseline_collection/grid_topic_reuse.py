# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Carry WebOrganizer topic labels from one corpus's grid onto another that shares documents.

A topic label is a pure function of ``(url, text)``: the classifier reads the rendered page (url + text,
capped at ``LABEL_TEXT_CHARS``) and nothing else. ``id`` is the datakit content hash of the full text, so a
target document whose ``(id, url)`` pair appears in the source grid's topic tables would be labelled exactly
as it was there; only target documents with no such match need the TPU. This is what lets
``resiliparse_c075_10k`` (the shipped c075 dedup) reuse the topic stage of ``resiliparse_10k`` (the paper's
dedup of the same 10,364 WARCs) instead of re-running a 137M-param model over 320M documents.

Quality scores are NOT carried over: the scorer's input changed in October (512-token windows of the
tokenize stage's ids instead of 2,000-character windows), so a pre-October quality table is not what
``grid_label`` produces today.

    # 1. index the source tables, then write one prefill parquet per target shard
    python -m experiments.baseline_collection.grid_topic_reuse build \\
        --source-topic-dir gs://marin-us-central2/datakit/topic_reuse/resiliparse_10k_gridv1 \\
        --dataset resiliparse_c075_10k --output-base gs://marin-us-central2 --workers 16

    # 2. compare the reused labels with fresh ones on shards the topic stage already scored
    python -m experiments.baseline_collection.grid_topic_reuse validate \\
        --dataset resiliparse_c075_10k --output-base gs://marin-us-central2

    # 3. label with the prefill: the topic model only runs on misses
    python -m experiments.baseline_collection.grid_label label --dataset resiliparse_c075_10k \\
        --stages topic --topic-prefill <prefill dir> ...

A prefill parquet holds, in target-shard row order, ``id`` (asserted equal to the target's own ids when
used), ``hit``, and the source's ``cluster_24``/``topic_prob``/``token_length`` (zero on misses).
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import fsspec
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import xxhash

from experiments.baseline_collection import grid_corpora
from experiments.baseline_collection.grid_corpora import (
    GRID_CORPORA,
    NUM_TOPICS,
    Stage,
    done_marker,
    list_shards,
    output_stem,
    read_shard,
    resolve,
    stage_shard_output,
)
from experiments.fsspec_paths import fsspec_exists, fsspec_glob

logger = logging.getLogger(__name__)

PREFILL_ROOT = "datakit/topic_prefill"
TOPIC_COLUMN = f"cluster_{NUM_TOPICS}"
SOURCE_COLUMNS = ["id", "url", TOPIC_COLUMN, "topic_prob", "token_length"]
# Fresh-vs-reused agreement below this on the validation shards means the source labels are not what
# today's topic stage produces (e.g. the transformers-5 rope bug), so reuse must not proceed.
MIN_AGREEMENT = 0.99


def prefill_dir(dataset: str, source_name: str) -> str:
    """Prefill tree for ``dataset`` built from ``source_name``'s topic tables."""
    return f"{grid_corpora.OUTPUT_BASE}/{PREFILL_ROOT}/{dataset}_from_{source_name}"


def prefill_path(directory: str, shard: str) -> str:
    return f"{directory}/{output_stem(shard)}.parquet"


def prefill_stats_path(directory: str, shard: str) -> str:
    """Written after the parquet, so its existence marks the shard complete."""
    return f"{directory}/_stats/{output_stem(shard)}.json"


def pair_keys(ids: list[str], urls: list[str]) -> np.ndarray:
    """64-bit key of each ``(id, url)`` pair; the low half of the id is checked separately on lookup."""
    return np.fromiter(
        (xxhash.xxh3_64_intdigest(f"{i}\t{u}".encode()) for i, u in zip(ids, urls, strict=True)),
        dtype=np.uint64,
        count=len(ids),
    )


def id_low_words(ids: list[str]) -> np.ndarray:
    return np.fromiter((int(i[16:], 16) for i in ids), dtype=np.uint64, count=len(ids))


@dataclass(frozen=True)
class TopicIndex:
    """Source labels sorted by pair key; ``valid`` is False where one key carries conflicting labels."""

    keys: np.ndarray
    id_low: np.ndarray
    topics: np.ndarray
    probs: np.ndarray
    lengths: np.ndarray
    valid: np.ndarray

    def lookup(self, ids: list[str], urls: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """``(hit, position)`` for each target document."""
        keys = pair_keys(ids, urls)
        pos = np.minimum(np.searchsorted(self.keys, keys), len(self.keys) - 1)
        hit = (self.keys[pos] == keys) & (self.id_low[pos] == id_low_words(ids)) & self.valid[pos]
        return hit, pos


def _index_file(path: str) -> tuple[np.ndarray, ...]:
    with fsspec.open(path, "rb") as fh:
        table = pq.read_table(fh, columns=SOURCE_COLUMNS)
    ids = table.column("id").to_pylist()
    urls = table.column("url").to_pylist()
    return (
        pair_keys(ids, urls),
        id_low_words(ids),
        table.column(TOPIC_COLUMN).to_numpy().astype(np.int8),
        table.column("topic_prob").to_numpy().astype(np.float32),
        table.column("token_length").to_numpy().astype(np.int32),
    )


def build_index(source_topic_dir: str, workers: int) -> TopicIndex:
    """Index every topic table under ``source_topic_dir`` (top level only: counts/ and _done/ are skipped)."""
    paths = sorted(fsspec_glob(f"{source_topic_dir.rstrip('/')}/*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no topic tables under {source_topic_dir}")
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        parts = list(pool.map(_index_file, paths, chunksize=16))
    keys, id_low, topics, probs, lengths = (np.concatenate([p[k] for p in parts]) for k in range(5))
    del parts
    order = np.argsort(keys, kind="stable")
    keys, id_low, topics, probs, lengths = (a[order] for a in (keys, id_low, topics, probs, lengths))
    del order

    # A key seen twice is the same (text, url) labelled twice; keep it only if every copy agrees.
    same = keys[1:] == keys[:-1]
    conflict = same & ((id_low[1:] != id_low[:-1]) | (topics[1:] != topics[:-1]) | (lengths[1:] != lengths[:-1]))
    run_start = np.concatenate([[True], ~same])
    run_id = np.cumsum(run_start) - 1
    bad_runs = np.unique(run_id[1:][conflict])
    first = np.flatnonzero(run_start)
    valid = ~np.isin(np.arange(len(first)), bad_runs)
    index = TopicIndex(keys[first], id_low[first], topics[first], probs[first], lengths[first], valid)
    logger.info(
        "indexed %d tables: %d rows, %d distinct (id, url) pairs, %d conflicting pairs dropped, %.0fs",
        len(paths),
        len(keys),
        len(first),
        int((~valid).sum()),
        time.monotonic() - started,
    )
    return index


_INDEX: TopicIndex | None = None


def _prefill_shard(args: tuple[str, str, str]) -> dict:
    dataset, shard, out_dir = args
    stats_path = prefill_stats_path(out_dir, shard)
    if fsspec_exists(stats_path):
        with fsspec.open(stats_path) as fh:
            return json.load(fh)
    assert _INDEX is not None
    corpus = resolve(dataset, "native")
    docs = read_shard(shard, corpus, 0)  # ids hash the full text; the text itself is not needed here
    if len(docs):
        hit, pos = _INDEX.lookup(docs.ids, docs.urls)
    else:
        hit, pos = np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int64)
    table = pa.table(
        {
            "id": docs.ids,
            "hit": pa.array(hit),
            TOPIC_COLUMN: pa.array(np.where(hit, _INDEX.topics[pos], 0).astype(np.int32)),
            "topic_prob": pa.array(np.where(hit, _INDEX.probs[pos], 0).astype(np.float32)),
            "token_length": pa.array(np.where(hit, _INDEX.lengths[pos], 0).astype(np.int32)),
        }
    )
    with fsspec.open(prefill_path(out_dir, shard), "wb") as fh:
        pq.write_table(table, fh, compression="zstd")
    stats = {"stem": output_stem(shard), "n_docs": len(docs), "hits": int(hit.sum())}
    with fsspec.open(stats_path, "w") as fh:
        json.dump(stats, fh)
    return stats


def run_build(dataset: str, source_topic_dir: str, source_name: str, workers: int) -> None:
    global _INDEX
    out_dir = prefill_dir(dataset, source_name)
    shards = list_shards(resolve(dataset, "native"))
    logger.info("%s: %d target shards -> %s", dataset, len(shards), out_dir)
    _INDEX = build_index(source_topic_dir, workers)
    started = time.monotonic()
    n_docs = hits = 0
    # Fork (as everywhere here) so workers share the index copy-on-write and inherit OUTPUT_BASE.
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for done, stats in enumerate(pool.map(_prefill_shard, [(dataset, s, out_dir) for s in shards]), start=1):
            n_docs += stats["n_docs"]
            hits += stats["hits"]
            if done % 200 == 0 or done == len(shards):
                logger.info(
                    "  %d/%d shards, %d docs, hit rate %.4f, %.0fs",
                    done,
                    len(shards),
                    n_docs,
                    hits / max(n_docs, 1),
                    time.monotonic() - started,
                )
    summary = {"dataset": dataset, "source": source_topic_dir, "shards": len(shards), "n_docs": n_docs, "hits": hits}
    with fsspec.open(f"{out_dir}/_SUMMARY.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    logger.info("prefill DONE: %s", summary)


def _compare_shard(args: tuple[str, str, str]) -> dict | None:
    dataset, shard, out_dir = args
    if not fsspec_exists(done_marker(dataset, Stage.TOPIC, shard)):
        return None
    with fsspec.open(prefill_path(out_dir, shard), "rb") as fh:
        prefill = pq.read_table(fh)
    with fsspec.open(stage_shard_output(dataset, Stage.TOPIC, shard), "rb") as fh:
        fresh = pq.read_table(fh, columns=["id", TOPIC_COLUMN, "topic_prob", "token_length"])
    if prefill.column("id").to_pylist() != fresh.column("id").to_pylist():
        raise RuntimeError(f"{shard}: prefill ids do not match the fresh topic table row for row")
    hit = prefill.column("hit").to_numpy(zero_copy_only=False)
    same_topic = prefill.column(TOPIC_COLUMN).to_numpy()[hit] == fresh.column(TOPIC_COLUMN).to_numpy()[hit]
    prob_diff = np.abs(prefill.column("topic_prob").to_numpy()[hit] - fresh.column("topic_prob").to_numpy()[hit])
    same_length = prefill.column("token_length").to_numpy()[hit] == fresh.column("token_length").to_numpy()[hit]
    return {
        "shard": output_stem(shard),
        "n_docs": len(hit),
        "hits": int(hit.sum()),
        "same_topic": int(same_topic.sum()),
        "same_length": int(same_length.sum()),
        "prob_diff_max": float(prob_diff.max()) if prob_diff.size else 0.0,
        "prob_diff_sum": float(prob_diff.sum()),
    }


def run_validate(dataset: str, source_name: str, workers: int) -> None:
    """Agreement between reused and freshly computed topic labels on shards the topic stage already scored."""
    out_dir = prefill_dir(dataset, source_name)
    shards = list_shards(resolve(dataset, "native"))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        rows = [r for r in pool.map(_compare_shard, [(dataset, s, out_dir) for s in shards]) if r]
    if not rows:
        raise RuntimeError("no target shard has a fresh topic table to validate against")
    hits = sum(r["hits"] for r in rows)
    summary = {
        "shards": len(rows),
        "n_docs": sum(r["n_docs"] for r in rows),
        "hits": hits,
        "topic_agreement": sum(r["same_topic"] for r in rows) / hits,
        "token_length_agreement": sum(r["same_length"] for r in rows) / hits,
        "prob_diff_mean": sum(r["prob_diff_sum"] for r in rows) / hits,
        "prob_diff_max": max(r["prob_diff_max"] for r in rows),
        "worst_shards": sorted(rows, key=lambda r: r["same_topic"] / max(r["hits"], 1))[:5],
    }
    summary["hit_rate"] = hits / summary["n_docs"]
    summary["passed"] = summary["topic_agreement"] >= MIN_AGREEMENT
    with fsspec.open(f"{out_dir}/_VALIDATION.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    logger.info("validation: %s", json.dumps(summary, indent=1))
    if not summary["passed"]:
        raise RuntimeError(f"topic agreement {summary['topic_agreement']:.4f} < {MIN_AGREEMENT}; do not reuse")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["build", "validate"])
    parser.add_argument("--dataset", required=True, choices=list(GRID_CORPORA))
    parser.add_argument("--source-topic-dir", default=None, help="Source grid's topic tables (build only).")
    parser.add_argument(
        "--source-name",
        required=True,
        help="Source corpus name, used to name the prefill tree, e.g. resiliparse_10k.",
    )
    parser.add_argument(
        "--output-base", required=True, help="Bucket root of the target grid, e.g. gs://marin-us-central2."
    )
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    grid_corpora.OUTPUT_BASE = args.output_base
    if args.command == "build":
        if not args.source_topic_dir:
            raise ValueError("--source-topic-dir is required for build")
        run_build(args.dataset, args.source_topic_dir, args.source_name, args.workers)
        return
    run_validate(args.dataset, args.source_name, args.workers)


if __name__ == "__main__":
    main()
