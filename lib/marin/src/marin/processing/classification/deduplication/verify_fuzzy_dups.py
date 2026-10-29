# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The fork's as-run cluster-text verifier and the artifact its c075 runs wrote.

Upstream replaced this verifier with
:mod:`~marin.processing.classification.deduplication.cluster_verify`, which reads
a stricter cluster-text artifact (``_SUCCESS``, a full manifest, no
``source_tag`` column) than ``experiments/datakit/scripts/fuzzy_cluster_text.py``
writes, and records a different artifact type. The fork's c075 trees were built
by the code below, and ``experiments/baseline_collection/verified_dedup.py``
still drives it, so it stays here unchanged. The duplicate rule itself is shared:
:func:`~marin.processing.classification.deduplication.cluster_dedup.find_duplicates`
solves each batch.

Output rows follow the shape the store consumes::

    {id, dup_doc, dup_cluster_id, dup_representative_id,
     dup_representative_source_tag, dup_containment, dup_jaccard,
     dup_novel_tokens, dup_comparisons}

One file per normalized shard, named after it, so the tree is co-partitioned
with the normalized data and with every other attribute tree.

:class:`VerifiedFuzzyDupsAttrData` records ``rule``. The pipeline verifier's
``verification`` and ``local_representatives`` fields are always null here: the
fork never ran that verifier, and they stay on the model only so the artifact
JSON matches what the as-run code wrote.
"""

import logging
import time
from collections.abc import Iterator
from typing import Any

import pyarrow.parquet as pq
from fray.types import ResourceConfig
from pydantic import BaseModel
from rigging.filesystem.storage_path import StoragePath, prefix_join
from zephyr import counters
from zephyr.context import MAX_IRIS_WORKER_REPLICAS, ZephyrContext
from zephyr.dataset import Dataset
from zephyr.worker_context import zephyr_worker_ctx
from zephyr.writers import write_parquet_file

from marin.datakit.copartitioned import write_copartitioned_source_manifest
from marin.datakit.source_key import datakit_source_key
from marin.execution.step_spec import StepSpec
from marin.execution.step_status import STATUS_SUCCESS, StatusFile, worker_id
from marin.processing.classification.deduplication.cluster_dedup import (
    ClusterDedupParams,
    ClusterDocument,
    find_duplicates,
)
from marin.processing.classification.deduplication.cluster_text import (
    CLUSTER_TEXT_MANIFEST_FILENAME,
    CLUSTER_TEXT_SUBDIRECTORY,
    ClusterTextShard,
)
from marin.processing.classification.deduplication.cluster_verify import (
    CLUSTER_DUPLICATE_SCHEMA,
    COUNTER_PREFIX,
    DEFAULT_FILES_PER_TASK,
    DEFAULT_MAX_SHARD_FAILURES,
    DEFAULT_REDUCE_SHARDS,
    MAXIMUM_CLUSTER_CHARS,
    MAXIMUM_DOCUMENT_CHARS,
    VerifiedFuzzyDupsPerSource,
)

logger = logging.getLogger(__name__)

VERIFIED_FUZZY_DUPS_ATTR_DATA_VERSION = 3
CLUSTER_VERIFY_STAGE_VERSION = 1
_SHARED_SHARDS_KEY = "fuzzy_cluster_verify_shards"
_SIZE_BINS = (2, 4, 8, 16, 64, 256, 1024, 4096, 16384, 65536)


class VerifiedFuzzyDupsAttrData(BaseModel):
    """Sparse, co-partitioned markers for verified fuzzy duplicates."""

    version: str = f"v{VERIFIED_FUZZY_DUPS_ATTR_DATA_VERSION}"
    verification: None = None
    local_representatives: None = None
    rule: ClusterDedupParams
    sources: dict[str, VerifiedFuzzyDupsPerSource]
    counters: dict[str, int | float]

    def attr_dir_for_source(self, source_path: str) -> str:
        """Return the attribute directory for a materialized source path."""
        source_key = datakit_source_key(source_path)
        entry = self.sources.get(source_key)
        if entry is None:
            raise KeyError(f"Verified fuzzy duplicate attributes have no entry for source_key={source_key!r}")
        return entry.attr_dir


class ClusterTextManifest(BaseModel):
    """The fields of the fork's cluster-text manifest that verification reads."""

    version: str
    shards: list[ClusterTextShard]


def read_cluster_text_manifest(cluster_text: str) -> ClusterTextManifest:
    """Read the shard manifest of a materialized cluster-text dataset."""
    path = StoragePath(prefix_join(cluster_text, CLUSTER_TEXT_MANIFEST_FILENAME))
    return ClusterTextManifest.model_validate_json(path.read_bytes())


def _size_bin(size: int) -> str:
    for edge in _SIZE_BINS:
        if size < edge:
            return f"{edge:06d}"
    return "999999"


def _solve_text_shards(paths: list[str], params: ClusterDedupParams) -> Iterator[dict[str, Any]]:
    """Solve several grouped text files in one map task.

    Each file is solved independently, exactly as one task per file did. Only the
    shuffle sees the difference: one chunk per task instead of one per file.
    """
    for path in paths:
        yield from solve_text_shard(path, params)


def solve_text_shard(path: str, params: ClusterDedupParams) -> Iterator[dict[str, Any]]:
    """Solve every cluster in one grouped text file.

    The file is written sorted by ``cluster_key``, so a cluster is a contiguous
    run and the whole file streams without holding more than one cluster.
    """
    started = time.monotonic()
    columns = ["cluster_key", "dup_cluster_id", "id", "text", "file_idx", "source_tag"]
    clusters = 0
    duplicates = 0
    documents = 0
    chars = 0
    pending: list[dict[str, Any]] = []
    current: str | None = None

    def batches(members: list[dict[str, Any]]) -> Iterator[list[dict[str, Any]]]:
        """Split a cluster into byte-bounded batches, longest document first.

        The upstream split caps a cluster at 100,000 members, which does not
        cap its bytes: the same member count spans 220 MB in one cluster and
        2.4 GB in another, because document size correlates strongly inside a
        cluster. Solving builds an n-gram set per document, so peak memory runs
        several times the text and an unbounded cluster takes the worker down.
        Sorting longest-first keeps the best representative in the first batch,
        which is where most members find their match.
        """
        if sum(len(row["text"]) for row in members) <= MAXIMUM_CLUSTER_CHARS:
            yield members
            return
        counters.pipeline.update_counter(f"{COUNTER_PREFIX}/oversized_clusters", 1)
        ordered = sorted(members, key=lambda row: -len(row["text"]))
        batch: list[dict[str, Any]] = []
        size = 0
        for row in ordered:
            if batch and size + len(row["text"]) > MAXIMUM_CLUSTER_CHARS:
                yield batch
                batch, size = [], 0
            batch.append(row)
            size += len(row["text"])
        if batch:
            yield batch

    def solve(members: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        nonlocal clusters
        clusters += 1
        counters.pipeline.update_counter(f"{COUNTER_PREFIX}/cluster_size/{_size_bin(len(members))}", 1)
        if len(members) < 2:
            counters.pipeline.update_counter(f"{COUNTER_PREFIX}/singleton_groups", 1)
            return
        for chunk in batches(members):
            yield from _solve_batch(chunk)

    def _solve_batch(members: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        nonlocal duplicates
        if len(members) < 2:
            return
        cluster = [
            ClusterDocument(id=row["id"], text=row["text"], file_idx=row["file_idx"], source_tag=row["source_tag"])
            for row in members
        ]
        for removal in find_duplicates(cluster, params):
            member = members[removal.member_index]
            representative = members[removal.representative_index]
            duplicates += 1
            yield {
                "file_idx": member["file_idx"],
                "id": member["id"],
                "dup_doc": True,
                "dup_cluster_id": member["dup_cluster_id"],
                "dup_representative_id": representative["id"],
                "dup_representative_source_tag": representative["source_tag"],
                "dup_containment": removal.containment,
                "dup_jaccard": removal.jaccard,
                "dup_novel_tokens": removal.novel_tokens,
                "dup_comparisons": removal.comparisons,
            }

    # The file is written sorted by cluster_key, so a cluster is a contiguous
    # run and only one cluster is ever resident. That alone does not bound
    # memory: a single cluster can hold gigabytes of text, and one did -- a
    # 14 GiB shard drove a task to 185 GiB of RSS and was OOM-killed. Flushing
    # mid-cluster once the buffer passes the budget is what actually bounds it,
    # because the buffer is what grows, not the solver.
    pending_chars = 0
    with StoragePath(path).open("rb") as handle:
        for batch in pq.ParquetFile(handle).iter_batches(columns=columns, batch_size=8192):
            for row in batch.to_pylist():
                documents += 1
                chars += len(row["text"])
                if len(row["text"]) > MAXIMUM_DOCUMENT_CHARS:
                    counters.pipeline.update_counter(f"{COUNTER_PREFIX}/truncated_documents", 1)
                    row["text"] = row["text"][:MAXIMUM_DOCUMENT_CHARS]
                if row["cluster_key"] != current:
                    if pending:
                        yield from solve(pending)
                    pending = []
                    pending_chars = 0
                    current = row["cluster_key"]
                elif pending_chars > MAXIMUM_CLUSTER_CHARS:
                    # Still inside one cluster, but it no longer fits. Solve what
                    # is buffered and keep going: members split across flushes
                    # lose the chance to match each other, which is the same
                    # trade the upstream member-count split already makes.
                    counters.pipeline.update_counter(f"{COUNTER_PREFIX}/mid_cluster_flushes", 1)
                    yield from _solve_batch(pending)
                    pending = []
                    pending_chars = 0
                pending.append(row)
                pending_chars += len(row["text"])
    if pending:
        yield from solve(pending)

    counters.pipeline.update_counter(f"{COUNTER_PREFIX}/documents", documents)
    counters.pipeline.update_counter(f"{COUNTER_PREFIX}/text_chars", chars)
    counters.pipeline.update_counter(f"{COUNTER_PREFIX}/clusters", clusters)
    counters.pipeline.update_counter(f"{COUNTER_PREFIX}/duplicates", duplicates)
    counters.pipeline.update_counter(f"{COUNTER_PREFIX}/solve_seconds_milli", int((time.monotonic() - started) * 1000))


def _write_markers(file_idx: int, records: Iterator[dict[str, Any]], output_path: str) -> dict[str, Any]:
    """Write one shard's markers into the co-partitioned attribute tree."""
    shards: dict[int, ClusterTextShard] = zephyr_worker_ctx().get_shared(_SHARED_SHARDS_KEY)
    shard = shards[file_idx]
    path = prefix_join(_attr_dir(output_path, shard.source_tag), shard.basename)
    written = 0

    def rows() -> Iterator[dict[str, Any]]:
        nonlocal written
        for record in records:
            written += 1
            yield {field.name: record[field.name] for field in CLUSTER_DUPLICATE_SCHEMA}

    result = write_parquet_file(rows(), path, schema=CLUSTER_DUPLICATE_SCHEMA)
    return {**result, "file_idx": file_idx, "markers": written}


def _attr_dir(output_path: str, source_tag: str) -> str:
    return prefix_join(output_path, f"outputs/{source_tag}")


def verify_cluster_text(
    *,
    cluster_text: str,
    output_path: str,
    params: ClusterDedupParams,
    max_workers: int | None = None,
    worker_resources: ResourceConfig | None = None,
    map_task_resources: ResourceConfig | None = None,
    reduce_task_resources: ResourceConfig | None = None,
    text_file_limit: int | None = None,
    files_per_task: int = DEFAULT_FILES_PER_TASK,
    reduce_shards: int = DEFAULT_REDUCE_SHARDS,
    max_shard_failures: int = DEFAULT_MAX_SHARD_FAILURES,
) -> VerifiedFuzzyDupsAttrData:
    """Solve a materialized cluster-text dataset and write duplicate markers.

    Args:
        cluster_text: Root of the grouped text: ``text/*.parquet`` beside the
            ``manifest.json`` that names every normalized shard.
        output_path: Root of the attribute tree to write.
        params: The duplicate rule, recorded on the result.
        max_workers: Worker limit. Defaults to one worker per grouped text file.
        worker_resources: Shape of one worker.
        map_task_resources: Shape of one solving task.
        reduce_task_resources: Shape of one marker-writing task.
        text_file_limit: Solve only the first N grouped text files, for a smoke
            run over part of a materialized dataset. The source manifest still
            names every source, so a partial output stays readable.
        files_per_task: Grouped text files solved by one map task. Every reducer
            reads every map task's chunk, so the shuffle costs the product of the
            two counts: one file per task made 65,536 mappers against 8,192
            reducers, and each reducer opened all 65,536 chunks to find its
            120 MB slice. Grouping the map side divides that product without
            changing the result.
        reduce_shards: Reduce tasks. Markers are ~380 bytes and total about a
            terabyte, so a reducer holds a few hundred megabytes whatever this
            is; it exists to bound the fan-in, not to fit memory.
        max_shard_failures: Attempts one shard gets before the pipeline aborts.
            Zephyr defaults to 3, which is too few here: one reduce attempt
            opens every mapper's chunk, so the wave issues millions of requests
            and a brief object-store outage lands on several shards at once. The
            first production run died that way with seven shards out of 2,048
            exhausted, having already written most of its markers.

    Returns:
        The marker attribute tree, one directory per source key.
    """
    manifest = read_cluster_text_manifest(cluster_text)
    if not manifest.shards:
        raise ValueError(f"{cluster_text} manifest names no normalized shards")
    shards = {shard.file_idx: shard for shard in manifest.shards}

    text_dir = prefix_join(cluster_text, CLUSTER_TEXT_SUBDIRECTORY)
    paths = sorted(str(path) for path in StoragePath(prefix_join(text_dir, "*.parquet")).glob())
    if not paths:
        raise FileNotFoundError(f"No grouped text files under {text_dir}")
    if text_file_limit is not None:
        paths = paths[:text_file_limit]
    if files_per_task < 1:
        raise ValueError(f"files_per_task must be at least 1, got {files_per_task}")
    groups = [paths[start : start + files_per_task] for start in range(0, len(paths), files_per_task)]
    reduce_shards = max(1, min(len(shards), reduce_shards))
    logger.info(
        "Solving %d grouped text files as %d map tasks into %d reduce tasks with %s",
        len(paths),
        len(groups),
        reduce_shards,
        params.model_dump_json(),
    )

    context = ZephyrContext(
        name="fuzzy-cluster-verify",
        resources=worker_resources,
        max_workers=max_workers or min(len(groups), MAX_IRIS_WORKER_REPLICAS),
        max_shard_failures=max_shard_failures,
    )
    context.put(_SHARED_SHARDS_KEY, shards)
    pipeline = (
        Dataset.from_list(groups)
        .flat_map(lambda group: _solve_text_shards(group, params))
        .group_by(
            key=lambda record: record["file_idx"],
            reducer=lambda file_idx, records: _write_markers(file_idx, records, output_path),
            sort_by=lambda record: record["id"],
            num_output_shards=reduce_shards,
        )
    )
    outcome = context.execute(
        pipeline,
        verbose=True,
        map_task_resources=map_task_resources,
        reduce_task_resources=reduce_task_resources,
    )

    # Consumers resolve an attribute tree through its source manifest, the same
    # way they resolve every other co-partitioned Datakit output.
    source_tags = {shard.source_key: shard.source_tag for shard in manifest.shards}
    attr_dirs = {source_key: _attr_dir(output_path, source_tag) for source_key, source_tag in source_tags.items()}
    write_copartitioned_source_manifest(output_path=output_path, attr_dirs=attr_dirs)
    # A pinned dependency is pruned from the schedule only when its output
    # carries SUCCESS: step_is_built reads this file, and hero_data pins a
    # verified-duplicate tree with a step whose fn raises if anything runs it.
    # Without this the store fails at scheduling rather than on the data. A hand
    # run has no executor to write it; a run through cluster_verify_step gets
    # the real one instead.
    StatusFile(output_path, worker_id=worker_id()).write_status(STATUS_SUCCESS)

    markers = sum(result["markers"] for result in outcome.results)
    output_counters: dict[str, int | float] = dict(outcome.counters)
    output_counters[f"{COUNTER_PREFIX}/markers"] = markers
    output_counters[f"{COUNTER_PREFIX}/text_files"] = len(paths)
    logger.info("Wrote %d duplicate markers from %d grouped text files", markers, len(paths))
    return VerifiedFuzzyDupsAttrData(
        rule=params,
        sources={
            source_key: VerifiedFuzzyDupsPerSource(attr_dir=attr_dirs[source_key], source_tag=source_tag)
            for source_key, source_tag in source_tags.items()
        },
        counters=output_counters,
    )


def cluster_verify_step(
    *,
    name: str,
    cluster_text_step: StepSpec,
    params: ClusterDedupParams,
    max_workers: int | None = None,
    worker_resources: ResourceConfig | None = None,
    map_task_resources: ResourceConfig | None = None,
    reduce_task_resources: ResourceConfig | None = None,
    override_output_path: str | None = None,
) -> StepSpec:
    """Create a step that solves one materialized cluster-text dataset.

    The rule enters ``hash_attrs``, so moving a threshold moves the output path
    and the store below it rebuilds against the markers the new rule wrote.
    """
    return StepSpec(
        name=name,
        deps=[cluster_text_step],
        hash_attrs={
            "artifact_version": CLUSTER_VERIFY_STAGE_VERSION,
            "rule": params.model_dump(mode="json"),
        },
        fn=lambda output_path: verify_cluster_text(
            cluster_text=cluster_text_step.output_path,
            output_path=output_path,
            params=params,
            max_workers=max_workers,
            worker_resources=worker_resources,
            map_task_resources=map_task_resources,
            reduce_task_resources=reduce_task_resources,
        ),
        override_output_path=override_output_path,
    )
