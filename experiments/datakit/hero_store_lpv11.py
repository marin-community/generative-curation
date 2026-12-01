# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Split the tokenized lpv11 8M pool into the hero data's 40 x 5 (domain cluster, quality bucket) store.

The hero store (``datakit/store/harrier-all-sources-k40-q5-fuzzy-dedup-exempt16``) holds one Levanter cache
per ``(cluster_40, quality_bucket)`` cell, 200 cells, and the hero mixture weights those cells. This builds
the same layout for the decontaminated lpv11 8M pool from two inputs that already exist:

- :data:`CACHE`, the pool's Llama-3.1 tokenization (``fast_curation/tokenize_lpv11.py``): 4,130 caches
  ``part-NNNNN-of-04130``. The tokenize stage sorted the source shards by path and bundled them by size into
  those parts, so :func:`part_sources` recomputes which shards each part holds. Its documents carry no ids.
- the per-shard hero labels written by ``hero_labels_lpv11.py``, in source order.

A part's documents are joined to its labels by position. Every part must hold exactly as many documents as
its shards' labels, and a few documents at the start of its first and last shard are tokenized again and
compared, so a misaligned part fails before it is written.

The ids equal the Marin tokenizer's (``marin-community/marin-tokenizer``, which the hero store used)
except for the two reserved ids it renames, ``<|start_think|>`` and ``<|end_think|>``.

As in ``store/datakit_store.py``, each map task routes its documents into one run per cell (held in memory),
writes one cache per populated cell under ``{out}/cluster=C/quality=Q/``, and commits a sidecar last. The driver merges
each cell's task caches into one sharded ledger and writes the ``ClusteredStoreData`` artifact. Tasks that
committed a sidecar are skipped when the job is run again.

    python -m experiments.datakit.hero_store_lpv11 --out <prefix> --limit-tasks 2
"""

import argparse
import concurrent.futures
import dataclasses
import functools
import gzip
import itertools
import json
import logging
import os
import time
import uuid
from collections.abc import Iterator

import numpy as np
import pyarrow.parquet as pq
from fray.types import ResourceConfig
from levanter.data.text.formats import TextLmDatasetFormat
from levanter.store.jagged_array import JaggedArrayStore
from levanter.tokenizers import TokenizerBackend, load_tokenizer
from marin.execution.artifact import write_artifact
from marin.processing.tokenize._core import (
    bundle_files_by_size,
    compute_target_group_bytes,
    drop_sidecars,
    glob_with_sizes,
    text_preprocessor,
)
from rigging.filesystem.cluster_config import marin_prefix, marin_temp_bucket
from rigging.filesystem.storage_path import StoragePath, prefix_join
from zephyr import counters
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset
from zephyr.runners import InlineRunner

from experiments.datakit.cluster.quality.fast_transformer.artifact import BUCKET_EDGES
from experiments.datakit.hero_labels_lpv11 import K_COARSE, SOURCE, output_path
from experiments.datakit.store.bucket_writer import write_bucket_cache
from experiments.datakit.store.datakit_store import (
    ClusteredStoreData,
    _load_task_sidecar,
    _merge_per_bucket_ledgers,
    _task_sidecar_path,
    _TaskBucketStat,
    _TaskCompletion,
    _write_task_sidecar,
)

logger = logging.getLogger(__name__)

CACHE = "gs://marin-us-central2/tokenized/lpv11_fastpipe_v2_1_fused_c075_decon_8582115warcs-046835b/train"
LABELS = f"{SOURCE}_hero_labels"
STORE_NAME = "datakit/store/lpv11_8m_hero_k40_q5"
# The tokenizer CACHE was built with, and TokenizeConfig.max_workers then, which set its part sizes.
CACHE_TOKENIZER = "meta-llama/Meta-Llama-3.1-8B"
CACHE_TOKENIZE_MAX_WORKERS = 4096
QUALITY_BUCKETS = len(BUCKET_EDGES) + 1
CELLS = K_COARSE * QUALITY_BUCKETS

# Consecutive parts per map task: 826 tasks (the hero store used 384). A task holds its routed tokens in
# memory, about 5 x 16 GB of int32: its local scratch filled at ~95 GB, and 11 parts were OOM-killed at 320g.
PARTS_PER_TASK = 5
WORKER_CPUS = 32
WORKER_RAM = "320g"
# Tokens read from a part at once; the routing gather holds about 4x this in bytes.
READ_CHUNK_TOKENS = 1 << 28
# Documents tokenized again at the start of a part's first and last shard.
ALIGNMENT_CHECK_DOCS = 8
LABEL_READ_THREADS = 32
PARALLEL_CELL_WRITES = 4


@dataclasses.dataclass(frozen=True)
class Part:
    index: int
    path: str
    sources: list[str]


def part_sources(cache: str) -> list[Part]:
    """Recompute the tokenize stage's bundling of source shards into ``cache``'s parts."""
    ledger = json.loads(StoragePath(f"{cache}/shard_ledger.json").read_text())
    names = sorted(os.path.basename(p.rstrip("/")) for p in ledger["shard_rows"])
    files = sorted(drop_sidecars(glob_with_sizes([f"{SOURCE}/*.jsonl.gz"])), key=lambda f: f.path)
    total_bytes = sum(f.size for f in files)
    groups = list(bundle_files_by_size(files, compute_target_group_bytes(total_bytes, CACHE_TOKENIZE_MAX_WORKERS)))
    if len(groups) != len(names):
        raise ValueError(f"{len(files)} source shards bundle into {len(groups)} groups, but {cache} has {len(names)}")
    return [Part(i, f"{cache}/{name}", group) for i, (name, group) in enumerate(zip(names, groups, strict=True))]


def _label_cells(source: str) -> np.ndarray:
    with StoragePath(output_path(LABELS, source)).open("rb") as fh:
        table = pq.read_table(fh, columns=["cluster_40", "quality_bucket"])
    clusters = table.column("cluster_40").to_numpy()
    buckets = table.column("quality_bucket").to_numpy()
    if clusters.min(initial=0) < 0 or clusters.max(initial=0) >= K_COARSE:
        raise ValueError(f"{source}: cluster_40 outside [0, {K_COARSE})")
    if buckets.min(initial=0) < 0 or buckets.max(initial=0) >= QUALITY_BUCKETS:
        raise ValueError(f"{source}: quality_bucket outside [0, {QUALITY_BUCKETS})")
    return (clusters * QUALITY_BUCKETS + buckets).astype(np.int16)


def _first_texts(source: str, n: int) -> list[str]:
    with StoragePath(source).open("rb") as raw, gzip.open(raw, "rt", encoding="utf-8") as fh:
        return [json.loads(line)["text"] for line in itertools.islice(fh, n)]


@functools.cache
def _cache_encoder():
    return text_preprocessor(TextLmDatasetFormat(), load_tokenizer(CACHE_TOKENIZER, backend=TokenizerBackend.HF))


def _check_alignment(store: JaggedArrayStore, part: Part, source_rows: list[int]) -> None:
    """Tokenize the first documents of the part's first and last shard again and compare them to its rows."""
    encoder = _cache_encoder()
    first_rows = np.concatenate([[0], np.cumsum(source_rows)[:-1]])
    for k in sorted({0, len(part.sources) - 1}):
        texts = _first_texts(part.sources[k], ALIGNMENT_CHECK_DOCS)
        expected = [np.asarray(row["input_ids"]) for row in encoder([{"text": t} for t in texts])]
        rows = store.get_batch_sync([int(first_rows[k]) + i for i in range(len(texts))])
        for i, (want, got) in enumerate(zip(expected, rows, strict=True)):
            if not np.array_equal(want, got):
                raise ValueError(f"{part.path} row {first_rows[k] + i} is not document {i} of {part.sources[k]}")


def _route_part(store: JaggedArrayStore, part: Part, cells: np.ndarray, runs: dict) -> tuple[int, int]:
    """Append each of ``part``'s documents to its cell's run in ``runs``; return (rows, tokens)."""
    offsets = store.offsets[: store.num_rows + 1].read().result()
    rows = int(offsets[0])
    if rows != len(cells):
        raise ValueError(f"{part.path} holds {rows} documents but its {len(part.sources)} shards have {len(cells)}")
    ends = offsets[1:].astype(np.int64)
    starts = np.concatenate([[0], ends[:-1]])
    lengths = ends - starts
    doc = 0
    while doc < rows:
        # Whole documents up to READ_CHUNK_TOKENS, and at least one.
        stop = max(doc + 1, int(np.searchsorted(ends, starts[doc] + READ_CHUNK_TOKENS, side="right")))
        base = int(starts[doc])
        tokens = store.data[base : int(ends[stop - 1])].read().result()
        order = doc + np.argsort(cells[doc:stop], kind="stable")
        chunk_lengths = lengths[order]
        positions = np.repeat(starts[order] - base - (np.cumsum(chunk_lengths) - chunk_lengths), chunk_lengths)
        routed = tokens[positions + np.arange(len(positions))]
        cell_of = cells[order]
        bounds = np.flatnonzero(np.diff(cell_of)) + 1
        token_bounds = np.concatenate([[0], np.cumsum(chunk_lengths)])
        for lo, hi in zip(np.concatenate([[0], bounds]), np.concatenate([bounds, [len(order)]]), strict=True):
            cell_tokens, cell_lengths = runs[int(cell_of[lo])]
            cell_tokens.append(routed[token_bounds[lo] : token_bounds[hi]])
            cell_lengths.append(chunk_lengths[lo:hi])
        doc = stop
    return rows, int(ends[-1]) if rows else 0


def _rss_bytes() -> int:
    with open("/proc/self/statm") as fh:
        return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def _source_cells(sources: list[str]) -> list[np.ndarray]:
    with concurrent.futures.ThreadPoolExecutor(LABEL_READ_THREADS) as pool:
        return list(pool.map(_label_cells, sources))


def build_task(task: dict, *, out: str) -> dict:
    """Route one task's parts into per-cell local runs, write a cache per populated cell, commit its sidecar."""
    index, total = task["task"], task["total_tasks"]
    sidecar = _task_sidecar_path(out, index, total)
    if StoragePath(sidecar).exists():
        return {"sidecar_path": sidecar, "task": index, "resumed": 1}
    parts = [Part(**p) for p in task["parts"]]
    started = time.monotonic()
    rows = tokens = 0
    # Each cell's token chunks and document lengths, held in memory: a task's local scratch is too small.
    runs: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {c: ([], []) for c in range(CELLS)}
    for part in parts:
        per_source = _source_cells(part.sources)
        cells = np.concatenate(per_source)
        store = JaggedArrayStore.open(f"{part.path}/input_ids", mode="r", item_rank=1, dtype=np.int32)
        _check_alignment(store, part, [len(c) for c in per_source])
        part_rows, part_tokens = _route_part(store, part, cells, runs)
        rows += part_rows
        tokens += part_tokens
        logger.info(
            "task %d: routed %s: %d docs, %d tokens; holding %.1f GB, rss %.1f GB",
            index,
            part.path,
            part_rows,
            part_tokens,
            tokens * 4 / 1e9,
            _rss_bytes() / 1e9,
        )
    route_seconds = time.monotonic() - started
    attempt = uuid.uuid4().hex

    def write_cell(cell: int) -> _TaskBucketStat:
        cluster, quality = divmod(cell, QUALITY_BUCKETS)
        token_chunks, length_chunks = runs[cell]
        lengths = np.concatenate(length_chunks)
        cache = prefix_join(
            out, f"cluster={cluster}/quality={quality}/part-{index:05d}-of-{total:05d}-attempt-{attempt}"
        )
        ledger = write_bucket_cache(cache, token_chunks, lengths)
        token_chunks.clear()
        return _TaskBucketStat(cluster, quality, index, cache, ledger.total_num_rows, int(lengths.sum()))

    populated = sorted((c for c in range(CELLS) if runs[c][1]), key=lambda c: -sum(len(t) for t in runs[c][0]))
    with concurrent.futures.ThreadPoolExecutor(PARALLEL_CELL_WRITES) as pool:
        stats = sorted(pool.map(write_cell, populated), key=lambda s: (s.cluster, s.quality))
    if sum(s.rows for s in stats) != rows or sum(s.tokens for s in stats) != tokens:
        raise ValueError(f"task {index}: cell caches hold a different count than its parts")
    task_counters = {
        "hero_store/records_out": rows,
        "hero_store/tokens_out": tokens,
        "hero_store/route_seconds_max": route_seconds,
        "hero_store/task_seconds_max": time.monotonic() - started,
    }
    counters.pipeline.update_counter("hero_store/records_out", rows)
    counters.pipeline.update_counter("hero_store/tokens_out", tokens)
    _write_task_sidecar(sidecar, _TaskCompletion(buckets=stats, counters=task_counters))
    logger.info(
        "task %d: %d docs, %d tokens into %d cells in %.0fs", index, rows, tokens, len(stats), time.monotonic() - started
    )
    return {"sidecar_path": sidecar, "task": index, "resumed": 0}


def _tasks(parts: list[Part], limit: int | None) -> Iterator[dict]:
    groups = [parts[i : i + PARTS_PER_TASK] for i in range(0, len(parts), PARTS_PER_TASK)]
    for index, group in enumerate(groups[:limit]):
        yield {"task": index, "total_tasks": len(groups), "parts": [dataclasses.asdict(p) for p in group]}


def build(a: argparse.Namespace) -> None:
    parts = part_sources(a.cache)
    tasks = list(_tasks(parts, a.limit_tasks))
    logger.info("%d parts -> %d of %d tasks -> %s", len(parts), len(tasks), -(-len(parts) // PARTS_PER_TASK), a.out)
    ctx = ZephyrContext(
        name="hero-store-lpv11",
        resources=ResourceConfig.with_tpu(a.tpu, cpu=WORKER_CPUS, ram=WORKER_RAM, disk="64g"),
        coordinator_resources=ResourceConfig(cpu=2, ram="16g", preemptible=False),
        max_workers=min(a.max_workers, len(tasks)),
        chunk_storage_prefix=marin_temp_bucket(ttl_days=1, prefix="zephyr", source_prefix=a.out),
        stage_runner_factory=InlineRunner,
    )
    outcome = ctx.execute(Dataset.from_list(tasks).map(functools.partial(build_task, out=a.out)), verbose=True)
    sidecars = [str(r["sidecar_path"]) for r in outcome.results if r is not None]
    with concurrent.futures.ThreadPoolExecutor(64) as pool:
        completions = list(pool.map(_load_task_sidecar, sidecars))
    buckets = _merge_per_bucket_ledgers(task_bucket_stats=[s for c in completions for s in c.buckets], output_path=a.out)
    totals: dict[str, int | float] = {}
    for completion in completions:
        for name, value in completion.counters.items():
            totals[name] = max(totals.get(name, 0), value) if name.endswith("_max") else totals.get(name, 0) + value
    write_artifact(
        ClusteredStoreData(
            cache_path=a.out,
            cluster_view=K_COARSE,
            bucket_edges=list(BUCKET_EDGES),
            split="train",
            buckets=buckets,
            source_names=[SOURCE],
            tokenizer=CACHE_TOKENIZER,
            counters=totals,
        ),
        a.out,
    )
    logger.info(
        "%d tasks, %d cells, %d docs, %d tokens -> %s",
        len(completions),
        len(buckets),
        sum(b.total_elements for b in buckets),
        sum(b.total_tokens for b in buckets),
        a.out,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=CACHE)
    ap.add_argument("--out", default=None, help=f"Store prefix; defaults to <MARIN_PREFIX>/{STORE_NAME}.")
    ap.add_argument("--tpu", default="v4-8", help="Worker host type; the TPU itself is not used.")
    ap.add_argument("--max-workers", type=int, default=128)
    ap.add_argument("--limit-tasks", type=int, help="Build only the first N tasks (pilots).")
    a = ap.parse_args()
    a.out = a.out or prefix_join(marin_prefix(), STORE_NAME)
    build(a)


if __name__ == "__main__":
    # Zephyr pickles the task function; run it from the importable module so workers resolve it by reference.
    from experiments.datakit import hero_store_lpv11

    hero_store_lpv11.main()
