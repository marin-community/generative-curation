# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regroup a deduplicated pool into the release layout: one prefix per crawl, versioned.

Working shards mix about eight crawls each. The release keeps every deduplicated document, including
the ones decontamination removes, and marks those in ``decon_matches`` (the evals they matched; empty
for clean documents). Each crawl's clean and contaminated documents go to separate files, so a reader
can skip contaminated files whole::

    {out}/{data_dir}/crawl=<crawl>/part-NNNNN-of-MMMMM.parquet          decon_matches == []
    {out}/{data_dir}/crawl=<crawl>/contaminated-NNNNN-of-MMMMM.parquet  decon_matches != []
    {out}/manifest.json                 per-crawl counts (outside the hive prefix)
    {out}/parquet.paths.gz              every file, as keys under the published prefix
    {out}/clean.parquet.paths.gz        clean (part-*) files only

``--release`` names what to package: ``v1.0`` (the full 8M pool, published under
``projects/atlantic-cc/v1.0/``) or one of the DCLM competition pools from ``dclm_pools.py``, each
published as ``projects/marin/atlantic-cc-<scale>-v1.0/data-parquet/`` in Common Crawl's layout.
``{out}`` mirrors the published prefix: the GCS copy of key ``{prefix}/x`` is ``{out}/x``.

Three resumable steps, each an in-region Iris job (``all`` runs them in order):

1. ``pieces``: each task reads ``FILES_PER_TASK`` working shards, tags each record with its source
   WARC path (from the extraction worklist, via ``warc-paths``, which ``pieces`` runs first if needed)
   and the evals the decontamination filter matched, and streams it into one intermediate Parquet piece per crawl and
   kind under ``{stage}/pieces/crawl=<crawl>/kind=<kind>/``. A task's ``_done/`` marker is written
   last, so a restarted run skips finished batches.
2. ``parts``: groups each crawl's pieces of one kind, in order, into parts of about ``--part-mb`` (so
   every part count is known before writing), then writes each part. Existing parts are skipped.
3. ``manifest``: per-crawl record counts and parts; checks the totals against the decon summary.
"""

import argparse
import concurrent.futures
import gzip
import json
import logging
import os
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from enum import StrEnum

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
from fray.types import ResourceConfig
from rigging.filesystem.storage_path import StoragePath
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset, ShardInfo

from experiments.baseline_collection.decode_warcs_clean import _snapshot_of, _warc_path_hash
from experiments.fast_curation import shard_worklist
from experiments.fast_curation.spec import SPECS

logger = logging.getLogger(__name__)

POOL = "gs://marin-us-central2/documents/baseline_lpv11_fastpipe_v2_1_fused_deduped/8582115warcs"
SOURCE = f"{POOL}/deduped_c075"
DECON_RUN = f"{POOL}/decon_v4/filter-full-val-pooldf1000-codedf100"
OUT = f"{POOL}/release_1gb"
# Where the release lives in the Common Crawl bucket; the paths files list keys under it.
PUBLISHED_PREFIX = "projects/atlantic-cc"
TMP = "gs://marin-us-central2/tmp/ttl=14d"
STAGE = f"{TMP}/release_regroup"
VERSION = "v1.0"
# The DCLM competition pools rebuilt from the 8M pool by dclm_pools.py, each deduplicated and
# decontaminated on its own.
DCLM_POOLS = "gs://marin-us-central2/documents/atlantic_cc_dclm_pools"
DCLM_POOL_SCALES = ("400m-1x", "1b-1x", "3b-1x", "7b-1x", "7b-2x")
DCLM_POOL_DECON = "decon_v4/filter-full-val-pooldf1000-codedf100"
# Common Crawl's layout under projects/marin/: <release>/data-parquet/crawl=<crawl>/..., with the paths
# files and manifest in <release>/.
CC_DATA_DIR = "data-parquet"
# Index files beside the data prefix. The release prefix carries the version, so their names do not.
PATHS_FILE = "parquet.paths.gz"
CLEAN_PATHS_FILE = "clean.parquet.paths.gz"
MANIFEST_FILE = "manifest.json"
FILES_PER_TASK = 50
PART_MB = 1000  # Common Crawl asked for ~1 GB files
ZSTD_LEVEL = 9
WRITE_BATCH_ROWS = 10_000
READ_THREADS = 64
WORKLIST_SPEC = "lpv11_fastpipe_v2_1_fused"
CC_BUCKET_PREFIX = "s3://commoncrawl/"
DECON_FIELD = "decon_matches"
WARC_PATH_FIELD = "warc_path"
RELEASE_SCHEMA = pa.schema(
    [
        ("record_id", pa.string()),
        ("url", pa.string()),
        ("crawl", pa.string()),
        (WARC_PATH_FIELD, pa.string()),
        ("text", pa.string()),
        ("fasttext_score", pa.float64()),
        ("pooled_prob", pa.float64()),
        ("modernbert_prob", pa.float64()),
        ("exact_copies", pa.int64()),
        ("fuzzy_cluster_size", pa.int64()),
        (DECON_FIELD, pa.list_(pa.string())),
    ]
)
# Release field -> working-record field, for the fields copied straight from the record.
COLUMNS = {
    "record_id": "doc_id",
    "url": "url",
    "crawl": "snapshot",
    "text": "text",
    "fasttext_score": "fasttext_score",
    "pooled_prob": "pooled_prob",
    "modernbert_prob": "modernbert_prob",
    "exact_copies": "exact_copies",
    "fuzzy_cluster_size": "fuzzy_cluster_size",
}


class Kind(StrEnum):
    """Release file kind; the value is the file name prefix."""

    CLEAN = "part"
    CONTAMINATED = "contaminated"


@dataclass(frozen=True)
class ReleasePaths:
    """One release's inputs, its GCS mirror, and its key prefix in the Common Crawl bucket."""

    source: str
    decon_run: str
    out: str
    stage: str
    published_prefix: str
    data_dir: str


V1_0 = ReleasePaths(SOURCE, DECON_RUN, OUT, STAGE, PUBLISHED_PREFIX, VERSION)
RELEASE_NAMES = (VERSION, *DCLM_POOL_SCALES)


def release_paths(name: str) -> ReleasePaths:
    if name == VERSION:
        return V1_0
    if name not in DCLM_POOL_SCALES:
        raise ValueError(f"unknown release {name!r}; expected one of {RELEASE_NAMES}")
    root = f"{DCLM_POOLS}/{name}"
    return ReleasePaths(
        source=f"{root}/deduped_c075",
        decon_run=f"{root}/{DCLM_POOL_DECON}",
        out=f"{root}/release",
        stage=f"{TMP}/release_regroup_{name}",
        published_prefix=f"projects/marin/atlantic-cc-{name}-{VERSION}",
        data_dir=CC_DATA_DIR,
    )


def _schema(drop: list[str]) -> pa.Schema:
    return pa.schema([f for f in RELEASE_SCHEMA if f.name not in drop])


def _release_row(record: dict, warc_path: str, matches: list[str], schema: pa.Schema) -> dict:
    row = {name: record.get(COLUMNS[name]) for name in schema.names if name in COLUMNS}
    row[WARC_PATH_FIELD] = warc_path
    row[DECON_FIELD] = matches
    return row


def _read_jsonl(path: str) -> Iterator[dict]:
    with StoragePath(path).open("rb") as raw, gzip.open(raw, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def _read_parquet(path: str, **kwargs) -> pa.Table:
    with StoragePath(path).open("rb") as fh:
        return pq.read_table(fh, **kwargs)


LOOKUP_ROW_GROUP_ROWS = 20_000


def _lookup_path(stage: str) -> str:
    return f"{stage}/decon_lookup.parquet"


def _write_decon_lookup(decon_run: str, stage: str) -> None:
    """Copy the removed docs' ``source_file, doc_id, matched_evals`` into small row groups, sorted by file.

    The filter's ``removed_docs.parquet`` has two huge row groups; small ones let each batch read only
    the rows of its own source files.
    """
    table = _read_parquet(f"{decon_run}/removed_docs.parquet", columns=["source_file", "doc_id", "matched_evals"])
    table = table.sort_by("source_file")
    with StoragePath(_lookup_path(stage)).open("wb") as fh:
        pq.write_table(table, fh, compression="zstd", row_group_size=LOOKUP_ROW_GROUP_ROWS)
    logger.info("decon lookup: %d removed docs", table.num_rows)


def _decon_matches(stage: str, source_files: list[str]) -> dict[str, list[str]]:
    """``doc_id -> matched evals`` for every doc the decon filter removed from *source_files*."""
    table = _read_parquet(
        _lookup_path(stage),
        columns=["doc_id", "matched_evals"],
        filters=[("source_file", "in", [os.path.basename(p) for p in source_files])],
    )
    return dict(zip(table.column("doc_id").to_pylist(), table.column("matched_evals").to_pylist(), strict=True))


def _warc_paths_path(stage: str) -> str:
    return f"{stage}/warc_paths.parquet"


def _warc_key(crawl: str, warc_hash: str) -> str:
    return f"{crawl}/{warc_hash}"


def _worklist_shard(path: str) -> pa.Table:
    return _read_parquet(path, columns=["warc_path", "warc_hash"])


def warc_paths(stage: str) -> None:
    """Write ``(crawl, warc_hash) -> warc_path`` for every WARC in the extraction worklist.

    Records carry only ``warc_hash = sha256(s3 path)[:12]``. The worklist holds the full paths; the
    release stores them relative to the Common Crawl bucket, as Common Crawl's own path lists do.
    """
    root = shard_worklist.shards_root(SPECS[WORKLIST_SPEC])
    shards = sorted(str(m) for m in StoragePath(f"{root}/shard-*.parquet").glob())
    with concurrent.futures.ThreadPoolExecutor(READ_THREADS) as ex:
        table = pa.concat_tables(list(ex.map(_worklist_shard, shards)))
    paths = table.column("warc_path").to_pylist()
    hashes = table.column("warc_hash").to_pylist()
    keys, relative = [], []
    for path, warc_hash in zip(paths, hashes, strict=True):
        if not path.startswith(CC_BUCKET_PREFIX) or _warc_path_hash(path) != warc_hash:
            raise ValueError(f"unexpected worklist entry {path} / {warc_hash}")
        keys.append(_warc_key(_snapshot_of(path), warc_hash))
        relative.append(path.removeprefix(CC_BUCKET_PREFIX))
    if len(set(keys)) != len(keys):
        raise ValueError(f"{len(keys) - len(set(keys))} (crawl, warc_hash) collisions in the worklist")
    out = pa.table({"key": keys, WARC_PATH_FIELD: relative})
    with StoragePath(_warc_paths_path(stage)).open("wb") as fh:
        pq.write_table(out, fh, compression="zstd")
    logger.info("warc paths: %d WARCs from %d worklist shards", out.num_rows, len(shards))


def _load_warc_paths(stage: str) -> dict[str, str]:
    table = _read_parquet(_warc_paths_path(stage))
    return dict(zip(table.column("key").to_pylist(), table.column(WARC_PATH_FIELD).to_pylist(), strict=True))


# ---- pieces ---------------------------------------------------------------------------------------


class _PieceWriter:
    """Streams one batch's records into one Parquet piece per (crawl, kind)."""

    def __init__(self, stage: str, schema: pa.Schema, batch_id: int):
        self.stage, self.schema, self.batch_id = stage, schema, batch_id
        self.buffers: dict[tuple[str, Kind], list[dict]] = defaultdict(list)
        self.writers: dict[tuple[str, Kind], tuple] = {}

    def add(self, row: dict, kind: Kind) -> None:
        key = (row["crawl"], kind)
        buffer = self.buffers[key]
        buffer.append(row)
        if len(buffer) >= WRITE_BATCH_ROWS:
            self._flush(key)

    def _flush(self, key: tuple[str, Kind]) -> None:
        if key not in self.writers:
            crawl, kind = key
            path = f"{self.stage}/pieces/crawl={crawl}/kind={kind}/batch-{self.batch_id:06d}.parquet"
            # StoragePath.open returns an fsspec OpenFile; .open() gives the file object ParquetWriter needs.
            fh = StoragePath(path).open("wb").open()
            self.writers[key] = (fh, pq.ParquetWriter(fh, self.schema, compression="zstd"))
        self.writers[key][1].write_table(pa.Table.from_pylist(self.buffers.pop(key), schema=self.schema))

    def close(self) -> list[str]:
        for key in list(self.buffers):
            self._flush(key)
        for fh, writer in self.writers.values():
            writer.close()
            fh.close()
        return sorted(f"{crawl}/{kind}" for crawl, kind in self.writers)


def _pieces_task(stage: str, drop: list[str]):
    schema = _schema(drop)

    def run(batches: Iterator[tuple[int, list[str]]], shard: ShardInfo) -> Iterator[dict]:
        warc_path_of = _load_warc_paths(stage)
        for batch_id, paths in batches:
            removed = _decon_matches(stage, paths)
            writer = _PieceWriter(stage, schema, batch_id)
            n = n_contaminated = 0
            for path in paths:
                for record in _read_jsonl(path):
                    matches = removed.get(record[COLUMNS["record_id"]], [])
                    warc_path = warc_path_of[_warc_key(record["snapshot"], record["warc_hash"])]
                    row = _release_row(record, warc_path, matches, schema)
                    writer.add(row, Kind.CONTAMINATED if matches else Kind.CLEAN)
                    n += 1
                    n_contaminated += bool(matches)
            if n_contaminated != len(removed):
                raise RuntimeError(f"batch {batch_id}: {len(removed)} removed docs but {n_contaminated} tagged")
            outputs = writer.close()
            # Written last: a marker means every piece of this batch is complete.
            StoragePath(f"{stage}/pieces/_done/batch-{batch_id:06d}.json").write_bytes(
                json.dumps({"files": paths, "records": n, "contaminated": n_contaminated, "pieces": outputs}).encode()
            )
            yield {"batch": batch_id, "records": n, "contaminated": n_contaminated}

    return run


def pieces(
    source: str,
    decon_run: str,
    stage: str,
    drop: list[str],
    limit_files: int | None,
    max_workers: int,
    files_per_task: int,
) -> None:
    files = sorted(str(m) for m in StoragePath(f"{source}/*.jsonl.gz").glob())[:limit_files]
    batches = [(i // files_per_task, files[i : i + files_per_task]) for i in range(0, len(files), files_per_task)]
    done = {os.path.basename(str(m)) for m in StoragePath(f"{stage}/pieces/_done/*.json").glob()}
    todo = [b for b in batches if f"batch-{b[0]:06d}.json" not in done]
    logger.info("pieces: %d of %d batches left (%d source files)", len(todo), len(batches), len(files))
    if not todo:
        return
    if not StoragePath(_lookup_path(stage)).exists():
        _write_decon_lookup(decon_run, stage)
    if not StoragePath(_warc_paths_path(stage)).exists():
        warc_paths(stage)
    # Each worker holds the 8.6M-entry WARC path map (~2 GB) plus per-crawl buffers; 16g OOMs on heavy batches.
    resources = ResourceConfig(cpu=2, ram="32g")
    ctx = ZephyrContext(name="release-regroup-pieces", resources=resources, max_workers=max_workers)
    task = _pieces_task(stage, drop)
    ctx.execute(Dataset.from_list(todo).map_shard(task), map_task_resources=resources)


# ---- parts ----------------------------------------------------------------------------------------


def _plan_parts(stage: str, part_bytes: int) -> list[dict]:
    """Group each crawl's pieces of one kind, in batch order, into parts of about ``part_bytes``."""
    groups_by_key: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    prefix = f"{stage}/pieces/"
    # One listing with sizes; a size() call per piece is ~750k sequential requests.
    fs, pattern = fsspec.core.url_to_fs(f"{prefix}crawl=*/kind=*/*.parquet")
    for match, info in fs.glob(pattern, detail=True).items():
        path = fs.unstrip_protocol(match)
        crawl_dir, kind_dir = path.removeprefix(prefix).split("/")[:2]
        key = (crawl_dir.removeprefix("crawl="), kind_dir.removeprefix("kind="))
        groups_by_key[key].append((path, info["size"]))
    plan = []
    for (crawl, kind), items in sorted(groups_by_key.items()):
        groups, current, size = [], [], 0
        for path, n_bytes in sorted(items):
            current.append(path)
            size += n_bytes
            if size >= part_bytes:
                groups.append(current)
                current, size = [], 0
        if current:
            groups.append(current)
        plan += [{"crawl": crawl, "kind": kind, "part": i, "of": len(groups), "pieces": g} for i, g in enumerate(groups)]
    return plan


def _part_key(out: str, data_dir: str, part: dict) -> str:
    return f"{out}/{data_dir}/crawl={part['crawl']}/{part['kind']}-{part['part']:05d}-of-{part['of']:05d}.parquet"


def _parts_task(out: str, data_dir: str, zstd_level: int):
    def run(parts: Iterator[dict], shard: ShardInfo) -> Iterator[dict]:
        for part in parts:
            table = pa.concat_tables([_read_parquet(p) for p in part["pieces"]])
            with StoragePath(_part_key(out, data_dir, part)).open("wb") as fh:
                pq.write_table(
                    table, fh, compression="zstd", compression_level=zstd_level, row_group_size=WRITE_BATCH_ROWS
                )
            yield {"crawl": part["crawl"], "kind": part["kind"], "part": part["part"], "records": table.num_rows}

    return run


def parts(out: str, data_dir: str, stage: str, part_mb: int, zstd_level: int, max_workers: int) -> None:
    plan = _plan_parts(stage, part_mb * 1_000_000)
    with StoragePath(f"{stage}/parts_plan.json").open("w") as fh:
        json.dump(plan, fh)
    # A part is written whole, then closed, so an existing file is a finished part.
    existing = {str(m) for m in StoragePath(f"{out}/{data_dir}/crawl=*/*.parquet").glob()}
    todo = [p for p in plan if _part_key(out, data_dir, p) not in existing]
    logger.info("parts: %d of %d parts left over %d crawls", len(todo), len(plan), len({p["crawl"] for p in plan}))
    if not todo:
        return
    resources = ResourceConfig(cpu=2, ram="16g")
    ctx = ZephyrContext(name="release-regroup-parts", resources=resources, max_workers=max_workers)
    ctx.execute(Dataset.from_list(todo).map_shard(_parts_task(out, data_dir, zstd_level)), map_task_resources=resources)


# ---- manifest -------------------------------------------------------------------------------------


def _parquet_rows(path: str) -> int:
    with StoragePath(path).open("rb") as fh:
        return pq.ParquetFile(fh).metadata.num_rows


def manifest(release: ReleasePaths, version: str, check_totals: bool) -> None:
    out = release.out
    with StoragePath(f"{release.stage}/parts_plan.json").open("r") as fh:
        plan = json.load(fh)
    with concurrent.futures.ThreadPoolExecutor(READ_THREADS) as ex:
        rows = list(ex.map(_parquet_rows, [_part_key(out, release.data_dir, p) for p in plan]))
    crawls: dict[str, dict] = defaultdict(lambda: {str(k): {"records": 0, "files": 0} for k in Kind})
    for part, n in zip(plan, rows, strict=True):
        crawls[part["crawl"]][part["kind"]]["records"] += n
        crawls[part["crawl"]][part["kind"]]["files"] += 1
    totals = {str(k): sum(c[k]["records"] for c in crawls.values()) for k in Kind}
    result = {
        "version": version,
        "data": f"{CC_BUCKET_PREFIX}{release.published_prefix}/{release.data_dir}/",
        "records": sum(rows),
        "by_kind": totals,
        "crawls": dict(sorted(crawls.items())),
    }
    if check_totals:
        decon_run = release.decon_run
        with StoragePath(f"{decon_run}/export.json").open("r") as fh:
            export = json.load(fh)
        summary = export["summary"]
        expected = {Kind.CLEAN: summary["decon/docs_kept"], Kind.CONTAMINATED: summary["decon/docs_removed"]}
        for kind, n in expected.items():
            if totals[kind] != n:
                raise RuntimeError(f"release has {totals[kind]} {kind} records but the decon run has {n}")
        result["decontamination"] = {"method": export["method"], "run": decon_run}
    # Hive readers need {data_dir}/ to hold only crawl= partitions, so these sit one level above it.
    with StoragePath(f"{out}/{MANIFEST_FILE}").open("w") as fh:
        json.dump(result, fh, indent=1)
    published = [_part_key(release.published_prefix, release.data_dir, p) for p in plan]
    clean = [key for key, p in zip(published, plan, strict=True) if p["kind"] == Kind.CLEAN]
    for name, keys in ((PATHS_FILE, published), (CLEAN_PATHS_FILE, clean)):
        StoragePath(f"{out}/{name}").write_bytes(gzip.compress("".join(f"{k}\n" for k in keys).encode()))
    logger.info("manifest: %d records (%s) over %d crawls, %d files", sum(rows), totals, len(crawls), len(plan))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "step", choices=["warc-paths", "pieces", "parts", "manifest", "all"], help="all = pieces, parts, manifest."
    )
    ap.add_argument("--release", required=True, choices=RELEASE_NAMES)
    ap.add_argument("--out", help="Override the release's GCS mirror (test runs).")
    ap.add_argument("--stage", help="Override the release's staging prefix (test runs).")
    ap.add_argument("--skip-total-check", action="store_true", help="Skip manifest's decon total check (test runs).")
    ap.add_argument("--version", default=VERSION)
    ap.add_argument(
        "--drop", nargs="*", default=[], choices=[f.name for f in RELEASE_SCHEMA], help="Fields to leave out."
    )
    ap.add_argument("--part-mb", type=int, default=PART_MB)
    ap.add_argument("--zstd-level", type=int, default=ZSTD_LEVEL, help="Parquet zstd level (1-22).")
    ap.add_argument("--limit-files", type=int, help="Use only the first N source shards (test runs).")
    ap.add_argument("--max-workers", type=int, default=1000)
    ap.add_argument(
        "--files-per-task",
        type=int,
        default=FILES_PER_TASK,
        help="Source shards per pieces task. Batch ids depend on it, so keep it fixed across resumes of one stage.",
    )
    a = ap.parse_args()
    release = release_paths(a.release)
    release = replace(release, out=a.out or release.out, stage=a.stage or release.stage)
    if a.step == "warc-paths":
        warc_paths(release.stage)
    if a.step in ("pieces", "all"):
        pieces(release.source, release.decon_run, release.stage, a.drop, a.limit_files, a.max_workers, a.files_per_task)
    if a.step in ("parts", "all"):
        parts(release.out, release.data_dir, release.stage, a.part_mb, a.zstd_level, a.max_workers)
    if a.step in ("manifest", "all"):
        manifest(release, a.version, check_totals=not a.skip_total_check)


if __name__ == "__main__":
    main()
