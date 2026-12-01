# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Decontaminate the 8M c075 pool with the hero run's rule (decon v4) and track what was removed.

Matching is Marin ``main``'s FEATURE_FILTER_VERSION 4 (``experiments/fast_curation/decon_v4.py``,
copied from upstream), the version the hero run used: word 13-grams, a paragraph counts when at
least half of its 13-grams are eval phrases and it holds at least ``MIN_MATCHED_FEATURES`` distinct
ones, plus the hero source-local and global boilerplate drop sets. Each crawl is a drop-set source
(all CC-NEWS months together), standing in for the hero run's datasets.

Three nested eval sets, chosen per filter run with ``--eval-set``:

- ``hero``: ``aa-index-v4.1.1-v3`` as the hero run had it (118 lm-eval tasks, gsm8k among them,
  failed to load there);
- ``full``: the same corpus with those 118 tasks restaged (``decon_eval_corpus_fill.py``);
- ``full-val``: ``full`` plus every validation set our training runs report loss on
  (``experiments/scaling_law_sweeps/data_curation_math.py``): the 16 Paloma subsets (``val``
  split), the 7 Uncheatable Eval subsets (frozen 2025-09-01..14 dump), and LIMA.

``mark`` scores every doc once against the largest bloom (``MARK_EVAL_SET``) with no drop set and
one required phrase. Every option ``filter`` offers flags a subset of those docs: the smaller blooms
are subsets of it, drop sets hold only bloom hits, and two required phrases are stricter than one.
So ``filter`` re-scores only the candidates, and switching eval set or drop sets needs no re-mark.

Outputs, under the pool root ``POOL``:

- ``deduped_c075_decon-<eval_set>/``: one decontaminated copy per filtered eval set, same files and
  fields as ``deduped_c075/`` minus removed docs.
- ``decon_v4/``: blooms, drop sets, per-doc mark attributes, and per eval set ``filter-<eval_set>/``
  with the removed-doc sidecars, ``removed_docs.parquet`` (one row per removed doc with the evals it
  matched), ``summary.json`` and ``export.json``.
- ``EXPORT.json``: written by ``export``; names the chosen copy as the dataset to share.

Steps run in order as in-region Iris jobs (``--eval-set`` picks the copy for filter, manifest, export)::

    python -m experiments.fast_curation.decon_8m sample|bloom|stage-val|bloom-val|dropsets|mark|audit
    python -m experiments.fast_curation.decon_8m filter|manifest|export --eval-set full
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import logging
import os
import random
import re
from collections import Counter
from collections.abc import Iterator
from enum import StrEnum

import dupekit
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from fray.types import ResourceConfig
from marin.datakit.decon import _discover_eval_files, _load_drop_sets, _write_drop_set
from rigging.filesystem.storage_path import StoragePath
from zephyr import counters
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset, ShardInfo
from zephyr.readers import load_file

from experiments.datakit.decontam.config import (
    GLOBAL_DF_COMMON_MIN_ABS,
    GLOBAL_DF_COMMON_MIN_SOURCES,
    GLOBAL_DF_SAMPLE_DOCS,
    SOURCE_DF_COMMON_FRAC,
    SOURCE_DF_COMMON_MIN_ABS,
    SOURCE_DF_SAMPLE_DOCS,
)
from experiments.datakit.decontam.prepare_eval_corpus import DECON_EXCLUDED_EVAL_TASKS, EVAL_CORPUS_VERSION
from experiments.datasets.paloma import _PALOMA_SUBSETS
from experiments.datasets.uncheatable import UNCHEATABLE_SUBSETS
from experiments.fast_curation.decon_v4 import (
    NGramConfig,
    _bloom_hash,
    _document_overlap_and_matches,
    _extract_features,
    _extract_token_ngrams,
    _iter_paragraphs,
    _load_bloom,
    _short_exact_feature_from_tokens,
)

logger = logging.getLogger(__name__)

POOL = "gs://marin-us-central2/documents/baseline_lpv11_fastpipe_v2_1_fused_deduped/8582115warcs"
EVALS = "gs://marin-us-central2/datakit/decontam/evals"
SAMPLE_DIR = "gs://marin-us-central2/tmp/ttl=14d/decon8m/source_sample_1m"


class EvalSet(StrEnum):
    HERO = "hero"
    """The hero run's eval corpus, including its 118 load failures."""
    FULL = "full"
    """The hero corpus with the 118 failed lm-eval tasks restaged."""
    FULL_VAL = "full-val"
    """``full`` plus the Paloma, Uncheatable Eval and LIMA validation sets."""


# The validation sets our training runs report (experiments/datasets/{paloma,uncheatable}.py,
# experiments/lima.py; the frozen Uncheatable dump and LIMA hash in data_curation_math.py).
PALOMA_RAW = "gs://marin-us-central2/raw/paloma-fc6827/65cd6fc"
UNCHEATABLE_RAW = "gs://marin-us-central2/raw/uncheatable-eval/latest_43d8c7f4"
LIMA_RAW = "gs://marin-us-central2/raw/lima_text-68958e9/68958e9/train.jsonl.gz"
VAL_ROOT = f"{EVALS}/val-sets-paloma16-uncheatable7-lima"
# Every filter option re-scores candidates of this mark; it must be the largest eval set.
MARK_EVAL_SET = EvalSet.FULL_VAL
# The full-val bloom is sized to its actual phrase count (the hero sizing would overfill it).
BLOOM_HEADROOM = 1.25

EVAL_ROOTS = {
    EvalSet.HERO: f"{EVALS}/{EVAL_CORPUS_VERSION}",
    EvalSet.FULL: f"{EVALS}/{EVAL_CORPUS_VERSION}-fill",
}


class DropSets(StrEnum):
    """Boilerplate phrases excluded from matching when ``filter`` and ``audit`` score candidates."""

    PER_CRAWL = "per-crawl"
    """Every crawl's source-local drop set plus the global one (the hero method)."""
    NONE = "none"


class Scoring(StrEnum):
    """How boilerplate (drop-set) phrases enter a paragraph's overlap score."""

    V4 = "v4"
    """Upstream v4: boilerplate phrases are removed from both the hits and the paragraph's phrase count."""
    DROPS_AS_MISSES = "drops-as-misses"
    """Boilerplate phrases stay in the phrase count but never count as hits, so a mostly-boilerplate
    paragraph scores low instead of being scored on its few leftover phrases."""


# Hero constants (upstream experiments/datakit/reference_pipeline.py).
MIN_MATCHED_FEATURES = 2
FILTER_NGRAM = NGramConfig(ngram_length=13, stride=0, overlap_threshold=0.5, min_matched_features=MIN_MATCHED_FEATURES)
# The mark keeps every doc any filter option could remove (see the module docstring).
MARK_NGRAM = NGramConfig(ngram_length=13, stride=0, overlap_threshold=0.5, min_matched_features=1)
ESTIMATED_DOC_COUNT = 50_000_000
FALSE_POSITIVE_RATE = 1e-9
# Drop-set sample: 2,100 random docs from each of 60,000 random pool files, split by crawl, which
# gives each crawl roughly the hero's 1M-doc global sample.
SAMPLE_FILES = 60_000
SAMPLE_PER_FILE = 2_100
FLAGGED_SAMPLE_PER_FILE = 8
MANIFEST_READ_THREADS = 64
AUDIT_FILES = 3_000
# The 8M pool's document id. Other pools pass theirs with --id-field (unique within a file).
DEFAULT_ID_FIELD = "doc_id"
# --id-field for pools whose records carry no id (the Resiliparse baseline: text + url): a document is keyed
# by its line number in its file, which mark and filter both read in file order.
ROW_INDEX_ID = "@row"
INPUT_SUFFIX = ".jsonl.gz"
INDEX_BATCH_ROWS = 1_000_000
# Worker disk for the streaming steps (pool-totals, mark, filter): the node-local bloom copy plus slack. The
# 64g default fits no busy us-central2 v4 host (~84 GB disk, most of it held by the TPU task beside it).
STREAMING_WORKER_DISK = "16g"
STEPS = [
    "sample",
    "bloom",
    "stage-val",
    "bloom-val",
    "dropsets",
    "mark",
    "pool-totals",
    "candidate-counts",
    "pool-counts",
    "pool-reduce",
    "code-counts",
    "audit",
    "filter",
    "manifest",
    "export",
]
# Candidate phrase counts: attribute files per map task and hash partitions for the reduce.
COUNT_FILES_PER_TASK = 200
COUNT_PARTITIONS = 64
# Pool counts track only phrases in at least this many candidate docs; rarer ones affect too few removals.
TRACK_MIN_CANDIDATE_DF = 20
POOL_COUNT_FILES_PER_TASK = 25
# Code boilerplate: eval phrases common across real source files (licenses, imports, scaffolding).
CODE_CORPUS = "gs://marin-us-central2/raw/starcoderdata-720c8c/9fc30b5"
CODE_LANGUAGES = (
    "c",
    "cpp",
    "c-sharp",
    "java",
    "javascript",
    "typescript",
    "python",
    "php",
    "go",
    "rust",
    "ruby",
    "kotlin",
    "scala",
    "shell",
    "perl",
    "lua",
    "r",
    "dart",
    "haskell",
    "css",
    "html",
    "sql",
    "julia",
)
CODE_FILES_PER_LANGUAGE = 10


def _paths(pool: str) -> dict[str, str]:
    decon = f"{pool}/decon_v4"
    return {
        "decon": decon,
        "input": f"{pool}/deduped_c075",
        "attributes": f"{decon}/attributes-{MARK_EVAL_SET}",
        "index": f"{decon}/bloom-full/eval_hash_index.parquet",
        "val_index": f"{decon}/bloom-{EvalSet.FULL_VAL}/val_index.parquet",
        "export": f"{pool}/EXPORT.json",
        "pool_totals": f"{decon}/pool_totals.json",
    }


def _variant_name(
    eval_set: EvalSet,
    drop_sets: DropSets,
    scoring: Scoring,
    extra_min_df: int | None,
    pool_min_df: int | None,
    code_min_df: int | None = None,
) -> str:
    name = f"{eval_set}-{drop_sets}"
    if scoring is not Scoring.V4:
        name += f"-{scoring}"
    if extra_min_df is not None:
        name += f"-df{extra_min_df}"
    if pool_min_df is not None:
        name += f"-pooldf{pool_min_df}"
    if code_min_df is not None:
        name += f"-codedf{code_min_df}"
    return name


def _extras_suffix(pool_min_df: int | None, code_min_df: int | None) -> str:
    """Path suffix naming the extra boilerplate lists a filter run used ("" for none)."""
    suffix = f"-pooldf{pool_min_df}" if pool_min_df is not None else ""
    return suffix + (f"-codedf{code_min_df}" if code_min_df is not None else "")


def _filter_paths(pool: str, eval_set: EvalSet, extras: str = "") -> dict[str, str]:
    """Per-run filter outputs, so filters for different eval sets and boilerplate lists can coexist.

    ``full`` without extras keeps the unsuffixed names its first (75%-complete) run wrote, so that
    run resumes instead of rewriting ~21 TB.
    """
    if extras:
        run, output = f"{pool}/decon_v4/filter-{eval_set}{extras}", f"{pool}/deduped_c075_decon-{eval_set}{extras}"
    elif eval_set is EvalSet.FULL:
        run, output = f"{pool}/decon_v4", f"{pool}/deduped_c075_decon"
    else:
        run, output = f"{pool}/decon_v4/filter-{eval_set}", f"{pool}/deduped_c075_decon-{eval_set}"
    return {
        "output": output,
        "removed_parts": f"{run}/removed_parts",
        "removed": f"{run}/removed_docs.parquet",
        "summary": f"{run}/summary.json",
        "run_export": f"{run}/export.json",
    }


def _bloom_path(pool: str, eval_set: EvalSet) -> str:
    return f"{pool}/decon_v4/bloom-{eval_set}/filter.bin"


def _dropsets_dir(pool: str, eval_set: EvalSet) -> str:
    return f"{pool}/decon_v4/dropsets-{eval_set}"


def _input_files(input_dir: str) -> list[str]:
    return sorted(str(m) for m in StoragePath(f"{input_dir.rstrip('/')}/**/*{INPUT_SUFFIX}").glob())


def _read_jsonl(path: str) -> Iterator[dict]:
    with StoragePath(path).open("rb") as raw, gzip.open(raw, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def _read_parquet(path: str) -> pa.Table:
    with StoragePath(path).open("rb") as fh:
        return pq.read_table(fh)


def _write_parquet(path: str, table: pa.Table) -> None:
    with StoragePath(path).open("wb") as fh:
        pq.write_table(table, fh, compression="zstd")


# ---- sample ---------------------------------------------------------------------------------------


def drop_set_source(snapshot: str) -> str:
    """Drop-set source of a doc: its crawl (``CC-MAIN-2014-35``), with all CC-NEWS months as one source."""
    return "CC-NEWS" if snapshot.startswith("CC-NEWS") else snapshot


def _sample_file(path: str, k: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    keep: list[dict] = []
    for n, record in enumerate(_read_jsonl(path)):
        row = {"id": record[DEFAULT_ID_FIELD], "text": record["text"], "snapshot": record["snapshot"]}
        if len(keep) < k:
            keep.append(row)
        elif (j := rng.randrange(n + 1)) < k:
            keep[j] = row
    rng.shuffle(keep)
    return keep


def _sample_shard(sample_dir: str, per_file: int):
    def run(items: Iterator[tuple[int, str]], shard: ShardInfo) -> Iterator[dict]:
        for i, path in items:
            by_source: dict[str, list[dict]] = {}
            for row in _sample_file(path, per_file, i):
                by_source.setdefault(drop_set_source(row["snapshot"]), []).append({"id": row["id"], "text": row["text"]})
            for source, rows in by_source.items():
                _write_parquet(f"{sample_dir}/{source}/part-{i:06d}.parquet", pa.Table.from_pylist(rows))
                counters.pipeline.update_counter("decon_sample/docs", len(rows))
            yield {"file": path, "sources": len(by_source)}

    return run


def sample(pool: str, sample_dir: str, n_files: int, per_file: int, max_workers: int) -> None:
    """Sample ``per_file`` random docs from each of ``n_files`` random pool files, one directory per source.

    Each part is shuffled and holds docs of one file, so a source's first few thousand docs (the
    source-local drop set) span many files.
    """
    rng = random.Random(20261019)
    files = rng.sample(_input_files(_paths(pool)["input"]), n_files)
    ctx = ZephyrContext(name="decon-8m-sample", resources=ResourceConfig(cpu=1, ram="4g"), max_workers=max_workers)
    outcome = ctx.execute(Dataset.from_list(list(enumerate(files))).map_shard(_sample_shard(sample_dir, per_file)))
    logger.info(
        "sampled %d docs from %d files into %s (%d sources)",
        outcome.counters.get("decon_sample/docs", 0),
        n_files,
        sample_dir,
        len(_sample_sources(sample_dir)),
    )


def _sample_sources(sample_dir: str) -> list[str]:
    parts = StoragePath(f"{sample_dir.rstrip('/')}/*/*.parquet").glob()
    return sorted({os.path.basename(os.path.dirname(str(p))) for p in parts})


# ---- bloom ----------------------------------------------------------------------------------------


def _eval_record_files(root: str) -> list[str]:
    """Eval record files under *root*: Parquet only (the JSON files are manifests and source metadata)."""
    return sorted(
        p for p in _discover_eval_files([root], frozenset(DECON_EXCLUDED_EVAL_TASKS)) if p.endswith(".parquet")
    )


_INDEX_SCHEMA = pa.schema([("hash", pa.uint64()), ("eval_id", pa.string())])


def bloom(pool: str) -> None:
    """Build the ``full`` and ``hero`` v4 blooms in one pass, plus the ``full`` hash -> eval id index.

    The ``full`` corpus holds the hero corpus files unchanged plus the restaged tasks, so a record
    goes into the ``hero`` bloom when its file also exists in the hero corpus.
    """
    full_root, hero_root = EVAL_ROOTS[EvalSet.FULL], EVAL_ROOTS[EvalSet.HERO]
    hero_files = {p.removeprefix(hero_root) for p in _eval_record_files(hero_root)}
    blooms = {es: dupekit.Bloom(ESTIMATED_DOC_COUNT, FALSE_POSITIVE_RATE) for es in (EvalSet.HERO, EvalSet.FULL)}
    records = {es: 0 for es in (EvalSet.HERO, EvalSet.FULL)}
    batch: list[tuple[int, str]] = []
    with StoragePath(_paths(pool)["index"]).open("wb") as fh, pq.ParquetWriter(fh, _INDEX_SCHEMA) as writer:
        for path in _eval_record_files(full_root):
            in_hero = path.removeprefix(full_root) in hero_files
            for idx, record in enumerate(load_file(path)):
                text = record.get("text")
                if not text:
                    continue
                eval_id = str(record.get("id") or f"{path}::{idx}")
                hashes = {_bloom_hash(f) for f in _extract_features(str(text), MARK_NGRAM)}
                for h in hashes:
                    blooms[EvalSet.FULL].add(h)
                    if in_hero:
                        blooms[EvalSet.HERO].add(h)
                    batch.append((h, eval_id))
                records[EvalSet.FULL] += 1
                records[EvalSet.HERO] += in_hero
                if len(batch) >= INDEX_BATCH_ROWS:
                    writer.write_table(_index_table(batch))
                    batch = []
        if batch:
            writer.write_table(_index_table(batch))
    if records[EvalSet.HERO] == 0 or len(hero_files) == 0:
        raise RuntimeError(f"no hero eval records matched under {full_root}")
    for es, bf in blooms.items():
        StoragePath(_bloom_path(pool, es)).write_bytes(bf.save_bytes())
    logger.info("bloom: records %s from %d hero files", {str(k): v for k, v in records.items()}, len(hero_files))


def _index_table(rows: list[tuple[int, str]]) -> pa.Table:
    hashes, ids = zip(*rows, strict=True)
    return pa.table({"hash": pa.array(hashes, pa.uint64()), "eval_id": pa.array(ids, pa.string())}, schema=_INDEX_SCHEMA)


def _val_sources() -> list[tuple[str, str]]:
    """``(eval name, raw file glob)`` for every validation set in ``full-val``."""
    paloma = [(f"paloma_{s}", f"{PALOMA_RAW}/{d}/val/val*.jsonl.gz") for s, d in _PALOMA_SUBSETS.items()]
    uncheatable = [(f"uncheatable_{s}", f"{UNCHEATABLE_RAW}/{g}") for s, g in UNCHEATABLE_SUBSETS.items()]
    return [*paloma, *uncheatable, ("lima", LIMA_RAW)]


def stage_val() -> None:
    """Write each validation set as an eval-corpus artifact: ``{VAL_ROOT}/<name>/eval.parquet`` of ``id, text``."""
    manifest = {}
    for name, pattern in _val_sources():
        files = sorted(str(m) for m in StoragePath(pattern).glob())
        if not files:
            raise FileNotFoundError(f"{name}: nothing matches {pattern}")
        texts = [rec["text"] for f in files for rec in _read_jsonl(f) if rec.get("text")]
        rows = [{"id": f"{name}-{i}", "text": text} for i, text in enumerate(texts)]
        _write_parquet(f"{VAL_ROOT}/{name}/eval.parquet", pa.Table.from_pylist(rows))
        manifest[name] = {"source": pattern, "files": len(files), "records": len(rows)}
        logger.info("stage-val %s: %d records from %d files", name, len(rows), len(files))
    with StoragePath(f"{VAL_ROOT}/_manifest.json").open("w") as fh:
        json.dump(manifest, fh, indent=1)


def _val_record_files() -> list[str]:
    return sorted(str(m) for m in StoragePath(f"{VAL_ROOT}/*/eval.parquet").glob())


def _record_features(path: str) -> Iterator[tuple[str, set[int]]]:
    for idx, record in enumerate(load_file(path)):
        text = record.get("text")
        if text:
            hashes = {_bloom_hash(f) for f in _extract_features(str(text), MARK_NGRAM)}
            yield str(record.get("id") or f"{path}::{idx}"), hashes


def bloom_val(pool: str) -> None:
    """Build the ``full-val`` bloom (``full`` eval corpus plus the validation sets) and the val index.

    Sized to its phrase count: the ``full`` index rows (one per distinct phrase per record) plus the
    validation records' phrases, times ``BLOOM_HEADROOM``.
    """
    p = _paths(pool)
    val_files = _val_record_files()
    if len(val_files) != len(_val_sources()):
        raise FileNotFoundError(f"{len(val_files)} staged validation sets under {VAL_ROOT}; run stage-val")
    with StoragePath(p["index"]).open("rb") as fh:
        full_items = pq.ParquetFile(fh).metadata.num_rows
    val_items = sum(len(hashes) for path in val_files for _, hashes in _record_features(path))
    capacity = int((full_items + val_items) * BLOOM_HEADROOM)
    bf = dupekit.Bloom(capacity, FALSE_POSITIVE_RATE)
    for path in _eval_record_files(EVAL_ROOTS[EvalSet.FULL]):
        for _, hashes in _record_features(path):
            for h in hashes:
                bf.add(h)
    batch: list[tuple[int, str]] = []
    with StoragePath(p["val_index"]).open("wb") as fh, pq.ParquetWriter(fh, _INDEX_SCHEMA) as writer:
        for path in val_files:
            for eval_id, hashes in _record_features(path):
                for h in hashes:
                    bf.add(h)
                    batch.append((h, eval_id))
                if len(batch) >= INDEX_BATCH_ROWS:
                    writer.write_table(_index_table(batch))
                    batch = []
        if batch:
            writer.write_table(_index_table(batch))
    StoragePath(_bloom_path(pool, EvalSet.FULL_VAL)).write_bytes(bf.save_bytes())
    logger.info("bloom-val: %d full + %d validation phrases, capacity %d", full_items, val_items, capacity)


# ---- drop sets ------------------------------------------------------------------------------------


def _count_source(pool: str, sample_dir: str, eval_sets: list[EvalSet]):
    """Per source: write its local drop set and its global document frequencies, for each eval set.

    Mirrors upstream ``_sample_drop_set_shard``: the first ``SOURCE_DF_SAMPLE_DOCS`` docs give the
    local counts, the first ``GLOBAL_DF_SAMPLE_DOCS`` the global ones.
    """

    def run(sources: Iterator[str], shard: ShardInfo) -> Iterator[dict]:
        blooms = {es: _load_bloom(_bloom_path(pool, es)) for es in eval_sets}
        for source in sources:
            local = {es: Counter() for es in eval_sets}
            glob = {es: Counter() for es in eval_sets}
            n = n_local = 0
            parts = sorted(str(m) for m in StoragePath(f"{sample_dir}/{source}/*.parquet").glob())
            for part in parts:
                if n >= GLOBAL_DF_SAMPLE_DOCS:
                    break
                for text in _read_parquet(part).column("text").to_pylist():
                    if n >= GLOBAL_DF_SAMPLE_DOCS:
                        break
                    if not text:
                        continue
                    features = {_bloom_hash(f) for f in _extract_features(text, MARK_NGRAM)}
                    for es, bf in blooms.items():
                        hits = {h for h in features if h in bf}
                        glob[es].update(hits)
                        if n < SOURCE_DF_SAMPLE_DOCS:
                            local[es].update(hits)
                    n += 1
                    n_local += n <= SOURCE_DF_SAMPLE_DOCS
            threshold = max(SOURCE_DF_COMMON_MIN_ABS, int(SOURCE_DF_COMMON_FRAC * n_local))
            for es in eval_sets:
                root = _dropsets_dir(pool, es)
                _write_drop_set(f"{root}/{source}", [h for h, c in local[es].items() if c >= threshold])
                counts = pa.table(
                    {
                        "hash": pa.array(list(glob[es].keys()), pa.uint64()),
                        "df": pa.array(list(glob[es].values()), pa.int64()),
                    }
                )
                _write_parquet(f"{root}/_counts/{source}.parquet", counts)
            yield {"source": source, "docs": n, "local_docs": n_local}

    return run


def dropsets(pool: str, sample_dir: str, max_workers: int, eval_sets: list[EvalSet]) -> None:
    """Hero drop sets with v4 features: per-source local sets, then the cross-source global set.

    A phrase is globally common when it appears in at least ``GLOBAL_DF_COMMON_MIN_ABS`` sampled docs
    in total and in at least ``GLOBAL_DF_COMMON_MIN_SOURCES`` sources.
    """
    sources = _sample_sources(sample_dir)
    ctx = ZephyrContext(name="decon-8m-dropsets", resources=ResourceConfig(cpu=2, ram="24g"), max_workers=max_workers)
    ctx.execute(Dataset.from_list(sources).map_shard(_count_source(pool, sample_dir, eval_sets)))
    for es in eval_sets:
        root = _dropsets_dir(pool, es)
        with concurrent.futures.ThreadPoolExecutor(32) as ex:
            tables = list(ex.map(_read_parquet, [f"{root}/_counts/{s}.parquet" for s in sources]))
        grouped = pa.concat_tables(tables).group_by("hash").aggregate([("df", "sum"), ("df", "count")])
        common = grouped.filter(
            pc.and_(
                pc.greater_equal(grouped["df_sum"], GLOBAL_DF_COMMON_MIN_ABS),
                pc.greater_equal(grouped["df_count"], GLOBAL_DF_COMMON_MIN_SOURCES),
            )
        )
        _write_drop_set(f"{root}/_global", common["hash"].to_pylist())
        logger.info("drop sets %s: %d sources, %d global phrases", es, len(sources), common.num_rows)


def _drop_set_dirs(pool: str, eval_set: EvalSet) -> list[str]:
    """Every source-local drop set plus the global one.

    Files are not split by source, so each doc is matched with the union of all crawls' local drop
    sets rather than only its own crawl's.
    """
    root = _dropsets_dir(pool, eval_set)
    dirs = sorted(os.path.dirname(str(p)) for p in StoragePath(f"{root}/*/drop.parquet").glob())
    if f"{root}/_global" not in dirs:
        raise FileNotFoundError(f"no global drop set under {root}")
    return dirs


def _drop_hashes(
    pool: str,
    eval_set: EvalSet,
    drop_sets: DropSets,
    extra_min_df: int | None = None,
    pool_min_df: int | None = None,
    code_min_df: int | None = None,
) -> frozenset[int]:
    """The chosen drop sets, plus phrases common in the candidates (*extra_min_df*) or in the pool (*pool_min_df*)."""
    drop = frozenset() if drop_sets is DropSets.NONE else _load_drop_sets(_drop_set_dirs(pool, eval_set))
    if extra_min_df is not None:
        drop |= _candidate_common_phrases(pool, extra_min_df)
    if pool_min_df is not None:
        drop |= _pool_common_phrases(pool, pool_min_df)
    if code_min_df is not None:
        drop |= _code_common_phrases(pool, code_min_df)
    return drop


POOL_DROP_MIN_CRAWLS = 3


def _pool_common_phrases(pool: str, min_df: int) -> frozenset[int]:
    """Phrases in at least *min_df* pool docs across at least ``POOL_DROP_MIN_CRAWLS`` crawls (exact counts)."""
    root = _boilerplate_root(pool)
    hashes: set[int] = set()
    for part in range(COUNT_PARTITIONS):
        table = _read_parquet(f"{root}/pool_totals/part={part:03d}.parquet")
        keep = pc.and_(pc.greater_equal(table["df"], min_df), pc.greater_equal(table["crawls"], POOL_DROP_MIN_CRAWLS))
        hashes.update(table.filter(keep).column("hash").to_pylist())
    return frozenset(hashes)


def _candidate_common_phrases(pool: str, min_df: int) -> frozenset[int]:
    root = _boilerplate_root(pool)
    hashes: set[int] = set()
    for part in range(COUNT_PARTITIONS):
        table = _read_parquet(f"{root}/candidate_totals/part={part:03d}.parquet")
        hashes.update(table.filter(pc.greater_equal(table["df"], min_df)).column("hash").to_pylist())
    return frozenset(hashes)


# ---- mark -----------------------------------------------------------------------------------------

_ATTR_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("contaminated", pa.bool_()),
        ("max_overlap", pa.float64()),
        ("matched_hashes", pa.list_(pa.uint64())),
    ]
)
_FLAGGED_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("text", pa.string()),
        ("max_overlap", pa.float64()),
        ("matched_hashes", pa.list_(pa.uint64())),
    ]
)


def _boilerplate_root(pool: str) -> str:
    return f"{pool}/decon_v4/boilerplate"


def _count_batch(pool: str):
    root = _boilerplate_root(pool)

    def run(batches: Iterator[tuple[int, list[str]]], shard: ShardInfo) -> Iterator[dict]:
        for batch_id, paths in batches:
            counts: Counter[int] = Counter()
            for path in paths:
                table = _read_parquet(path).select(["contaminated", "matched_hashes"])
                for row in table.filter(table["contaminated"]).column("matched_hashes").to_pylist():
                    counts.update(set(row))
            hashes = np.fromiter(counts.keys(), dtype=np.uint64, count=len(counts))
            dfs = np.fromiter(counts.values(), dtype=np.int64, count=len(counts))
            part_of = hashes % COUNT_PARTITIONS
            for part in range(COUNT_PARTITIONS):
                sel = part_of == part
                _write_parquet(
                    f"{root}/candidate_batches/part={part:03d}/batch-{batch_id:05d}.parquet",
                    pa.table({"hash": hashes[sel], "df": dfs[sel]}),
                )
            yield {"batch": batch_id, "hashes": len(counts)}

    return run


def _count_reduce(pool: str):
    root = _boilerplate_root(pool)

    def run(parts: Iterator[int], shard: ShardInfo) -> Iterator[dict]:
        for part in parts:
            files = sorted(str(m) for m in StoragePath(f"{root}/candidate_batches/part={part:03d}/*.parquet").glob())
            with concurrent.futures.ThreadPoolExecutor(32) as ex:
                table = pa.concat_tables(list(ex.map(_read_parquet, files)))
            totals = table.group_by("hash").aggregate([("df", "sum")]).rename_columns(["hash", "df"])
            _write_parquet(f"{root}/candidate_totals/part={part:03d}.parquet", totals)
            yield {"part": part, "hashes": totals.num_rows}

    return run


def candidate_counts(pool: str, max_workers: int) -> None:
    """Pool-wide count of candidate docs containing each matched eval phrase (from the mark attributes).

    Counts only the mark's candidate docs (docs with a paragraph that already matched), so a phrase
    is undercounted where it sits in non-matching paragraphs. Writes per-partition totals
    (``hash``, ``df``) under ``decon_v4/boilerplate/candidate_totals/`` and a threshold summary.
    """
    p = _paths(pool)
    root = _boilerplate_root(pool)
    attrs = sorted(str(m) for m in StoragePath(f"{p['attributes']}/outputs/main/*.parquet").glob())
    batches = [
        (i // COUNT_FILES_PER_TASK, attrs[i : i + COUNT_FILES_PER_TASK])
        for i in range(0, len(attrs), COUNT_FILES_PER_TASK)
    ]
    resources = ResourceConfig(cpu=2, ram="16g")
    ctx = ZephyrContext(name="decon-8m-candidate-counts", resources=resources, max_workers=max_workers)
    ctx.execute(Dataset.from_list(batches).map_shard(_count_batch(pool)), map_task_resources=resources)
    ctx = ZephyrContext(name="decon-8m-candidate-reduce", resources=resources, max_workers=COUNT_PARTITIONS)
    ctx.execute(
        Dataset.from_list(list(range(COUNT_PARTITIONS))).map_shard(_count_reduce(pool)), map_task_resources=resources
    )
    df = np.concatenate(
        [
            _read_parquet(f"{root}/candidate_totals/part={i:03d}.parquet").column("df").to_numpy()
            for i in range(COUNT_PARTITIONS)
        ]
    )
    summary = {
        "attribute_files": len(attrs),
        "distinct_phrases": int(df.size),
        "phrases_at_least": {str(n): int((df >= n).sum()) for n in (50, 100, 500, 1_000, 4_000, 10_000, 100_000)},
    }
    with StoragePath(f"{root}/candidate_summary.json").open("w") as fh:
        json.dump(summary, fh, indent=1)
    logger.info("candidate-counts: %s", summary)


def _tracked_phrases(pool: str) -> np.ndarray:
    """Sorted hashes of phrases in at least ``TRACK_MIN_CANDIDATE_DF`` candidate docs."""
    root = _boilerplate_root(pool)
    arrays = []
    for part in range(COUNT_PARTITIONS):
        table = _read_parquet(f"{root}/candidate_totals/part={part:03d}.parquet")
        keep = table.filter(pc.greater_equal(table["df"], TRACK_MIN_CANDIDATE_DF))
        arrays.append(keep.column("hash").to_numpy())
    return np.sort(np.concatenate(arrays))


def _in_sorted(values: np.ndarray, sorted_set: np.ndarray) -> np.ndarray:
    """Membership mask of *values* in the sorted array *sorted_set* (binary search, no re-sort)."""
    idx = np.searchsorted(sorted_set, values)
    idx[idx == sorted_set.size] = 0
    return sorted_set[idx] == values


def _pool_count_batch(pool: str):
    root = _boilerplate_root(pool)

    def run(batches: Iterator[tuple[int, list[str]]], shard: ShardInfo) -> Iterator[dict]:
        tracked = _tracked_phrases(pool)
        for batch_id, paths in batches:
            counts: Counter[tuple[int, str]] = Counter()
            docs = 0
            for path in paths:
                for record in _read_jsonl(path):
                    docs += 1
                    feats = np.fromiter(
                        {_bloom_hash(f) for f in _extract_features(record["text"], MARK_NGRAM)}, dtype=np.uint64
                    )
                    hits = feats[_in_sorted(feats, tracked)]
                    source = drop_set_source(record["snapshot"])
                    counts.update((int(h), source) for h in hits)
            hashes = np.fromiter((h for h, _ in counts), dtype=np.uint64, count=len(counts))
            sources = [s for _, s in counts]
            dfs = np.fromiter(counts.values(), dtype=np.int64, count=len(counts))
            part_of = hashes % COUNT_PARTITIONS
            for part in range(COUNT_PARTITIONS):
                sel = np.flatnonzero(part_of == part)
                _write_parquet(
                    f"{root}/pool_batches/part={part:03d}/batch-{batch_id:06d}.parquet",
                    pa.table(
                        {
                            "hash": hashes[sel],
                            "crawl": pa.array([sources[i] for i in sel], pa.string()),
                            "df": dfs[sel],
                        }
                    ),
                )
            yield {"batch": batch_id, "docs": docs, "pairs": len(counts)}

    return run


def _pool_count_reduce(pool: str):
    root = _boilerplate_root(pool)

    def run(parts: Iterator[int], shard: ShardInfo) -> Iterator[dict]:
        for part in parts:
            files = sorted(str(m) for m in StoragePath(f"{root}/pool_batches/part={part:03d}/*.parquet").glob())
            with concurrent.futures.ThreadPoolExecutor(32) as ex:
                table = pa.concat_tables(list(ex.map(_read_parquet, files)))
            per_crawl = table.group_by(["hash", "crawl"]).aggregate([("df", "sum")])
            totals = per_crawl.group_by("hash").aggregate([("df_sum", "sum"), ("crawl", "count")])
            totals = totals.rename_columns(["hash", "df", "crawls"])
            _write_parquet(f"{root}/pool_totals/part={part:03d}.parquet", totals)
            yield {"part": part, "hashes": totals.num_rows}

    return run


def pool_counts(pool: str, max_workers: int, part: int, num_parts: int) -> None:
    """Exact pool-wide doc and crawl counts for every tracked phrase, over all 9.95B docs.

    Map runs as ``num_parts`` disjoint jobs (a Zephyr pool holds at most 1,000 workers); the
    ``part 0`` job also runs the reduce once every map batch is written. Finished batches are skipped.
    """
    p = _paths(pool)
    root = _boilerplate_root(pool)
    files = _input_files(p["input"])
    n = POOL_COUNT_FILES_PER_TASK
    batches = [(i // n, files[i : i + n]) for i in range(0, len(files), n)]
    done = {
        int(os.path.basename(str(m)).removeprefix("batch-").removesuffix(".parquet"))
        for m in StoragePath(f"{root}/pool_batches/part={COUNT_PARTITIONS - 1:03d}/*.parquet").glob()
    }
    todo = [b for b in batches[part::num_parts] if b[0] not in done]
    logger.info("pool-counts part %d/%d: %d of %d batches left", part, num_parts, len(todo), len(batches))
    resources = ResourceConfig(cpu=2, ram="16g")
    if todo:
        ctx = ZephyrContext(name=f"decon-8m-pool-counts-{part}", resources=resources, max_workers=max_workers)
        ctx.execute(Dataset.from_list(todo).map_shard(_pool_count_batch(pool)), map_task_resources=resources)


def pool_reduce(pool: str) -> None:
    """Sum the pool-count batches per phrase; write totals and a threshold summary."""
    root = _boilerplate_root(pool)
    resources = ResourceConfig(cpu=2, ram="32g")
    ctx = ZephyrContext(name="decon-8m-pool-reduce", resources=resources, max_workers=COUNT_PARTITIONS)
    ctx.execute(
        Dataset.from_list(list(range(COUNT_PARTITIONS))).map_shard(_pool_count_reduce(pool)),
        map_task_resources=resources,
    )
    tables = [_read_parquet(f"{root}/pool_totals/part={i:03d}.parquet") for i in range(COUNT_PARTITIONS)]
    df = np.concatenate([t.column("df").to_numpy() for t in tables])
    crawls = np.concatenate([t.column("crawls").to_numpy() for t in tables])
    summary = {
        "tracked_phrases": int(df.size),
        "phrases_at_least_3_crawls_and_df": {
            str(n): int(((df >= n) & (crawls >= 3)).sum()) for n in (50, 500, 1_000, 4_000, 10_000, 100_000)
        },
    }
    with StoragePath(f"{root}/pool_summary.json").open("w") as fh:
        json.dump(summary, fh, indent=1)
    logger.info("pool-counts reduce: %s", summary)


def _code_count_task(pool: str):
    root = _boilerplate_root(pool)

    def run(items: Iterator[tuple[int, str, str]], shard: ShardInfo) -> Iterator[dict]:
        tracked = _tracked_phrases(pool)
        for task_id, language, path in items:
            counts: Counter[int] = Counter()
            files = 0
            parquet = pq.ParquetFile(StoragePath(path).open("rb").open())
            for batch in parquet.iter_batches(columns=["content"], batch_size=5_000):
                for content in batch.column("content").to_pylist():
                    if not content:
                        continue
                    files += 1
                    feats = np.fromiter(
                        {_bloom_hash(f) for f in _extract_features(content, MARK_NGRAM)}, dtype=np.uint64
                    )
                    counts.update(int(h) for h in feats[_in_sorted(feats, tracked)])
            hashes = np.fromiter(counts.keys(), dtype=np.uint64, count=len(counts))
            dfs = np.fromiter(counts.values(), dtype=np.int64, count=len(counts))
            part_of = hashes % COUNT_PARTITIONS
            for part in range(COUNT_PARTITIONS):
                sel = part_of == part
                _write_parquet(
                    f"{root}/code_batches/part={part:03d}/task-{task_id:05d}.parquet",
                    pa.table({"hash": hashes[sel], "language": pa.array([language] * int(sel.sum())), "df": dfs[sel]}),
                )
            yield {"task": task_id, "language": language, "files": files}

    return run


def _code_count_reduce(pool: str):
    root = _boilerplate_root(pool)

    def run(parts: Iterator[int], shard: ShardInfo) -> Iterator[dict]:
        for part in parts:
            files = sorted(str(m) for m in StoragePath(f"{root}/code_batches/part={part:03d}/*.parquet").glob())
            with concurrent.futures.ThreadPoolExecutor(32) as ex:
                table = pa.concat_tables(list(ex.map(_read_parquet, files)))
            per_lang = table.group_by(["hash", "language"]).aggregate([("df", "sum")])
            totals = per_lang.group_by("hash").aggregate([("df_sum", "sum"), ("language", "count")])
            _write_parquet(
                f"{root}/code_totals/part={part:03d}.parquet", totals.rename_columns(["hash", "df", "languages"])
            )
            yield {"part": part, "hashes": totals.num_rows}

    return run


def code_counts(pool: str, max_workers: int) -> None:
    """Count tracked eval phrases across a StarCoderData sample: files and languages containing each.

    Our web crawl undercounts code boilerplate (license headers, import blocks, scaffolding), which is
    ubiquitous on GitHub but rare on web pages. Phrases common across real source files are not a
    fingerprint of any one eval file. Writes ``decon_v4/boilerplate/code_totals/`` and a summary.
    """
    root = _boilerplate_root(pool)
    items = []
    for language in CODE_LANGUAGES:
        files = sorted(str(m) for m in StoragePath(f"{CODE_CORPUS}/{language}/*.parquet").glob())
        if not files:
            raise FileNotFoundError(f"no StarCoderData files for {language}")
        items += [(language, f) for f in random.Random(language).sample(files, min(CODE_FILES_PER_LANGUAGE, len(files)))]
    tasks = [(i, language, f) for i, (language, f) in enumerate(items)]
    logger.info("code-counts: %d files over %d languages", len(tasks), len(CODE_LANGUAGES))
    resources = ResourceConfig(cpu=2, ram="16g")
    ctx = ZephyrContext(name="decon-8m-code-counts", resources=resources, max_workers=max_workers)
    ctx.execute(Dataset.from_list(tasks).map_shard(_code_count_task(pool)), map_task_resources=resources)
    ctx = ZephyrContext(name="decon-8m-code-reduce", resources=resources, max_workers=COUNT_PARTITIONS)
    ctx.execute(
        Dataset.from_list(list(range(COUNT_PARTITIONS))).map_shard(_code_count_reduce(pool)),
        map_task_resources=resources,
    )
    tables = [_read_parquet(f"{root}/code_totals/part={i:03d}.parquet") for i in range(COUNT_PARTITIONS)]
    df = np.concatenate([x.column("df").to_numpy() for x in tables])
    langs = np.concatenate([x.column("languages").to_numpy() for x in tables])
    summary = {
        "source_files": len(tasks),
        "phrases_seen": int(df.size),
        "phrases_at_least_df": {str(n): int((df >= n).sum()) for n in (10, 50, 100, 500, 1_000)},
        "phrases_at_least_df_2_languages": {str(n): int(((df >= n) & (langs >= 2)).sum()) for n in (10, 50, 100, 500)},
    }
    with StoragePath(f"{root}/code_summary.json").open("w") as fh:
        json.dump(summary, fh, indent=1)
    logger.info("code-counts: %s", summary)


def _code_common_phrases(pool: str, min_df: int) -> frozenset[int]:
    """Eval phrases in at least *min_df* StarCoderData source files."""
    root = _boilerplate_root(pool)
    hashes: set[int] = set()
    for part in range(COUNT_PARTITIONS):
        table = _read_parquet(f"{root}/code_totals/part={part:03d}.parquet")
        hashes.update(table.filter(pc.greater_equal(table["df"], min_df)).column("hash").to_pylist())
    return frozenset(hashes)


def _attributes_path(p: dict[str, str], input_path: str, kind: str = "main") -> str:
    name = os.path.basename(input_path).removesuffix(INPUT_SUFFIX) + ".parquet"
    return f"{p['attributes']}/outputs/{kind}/{name}"


def _doc_id(record: dict, id_field: str, row: int) -> str:
    return str(row) if id_field == ROW_INDEX_ID else record[id_field]


def _mark_shard(pool: str, reference: str, id_field: str):
    p = _paths(pool)

    def run(paths: Iterator[str], shard: ShardInfo) -> Iterator[dict]:
        bf = _load_bloom(_bloom_path(reference, MARK_EVAL_SET))
        for input_path in paths:
            rows, reservoir = [], []
            rng = random.Random(input_path)
            n_flagged = 0
            for row, record in enumerate(_read_jsonl(input_path)):
                doc_id = _doc_id(record, id_field, row)
                score, matched = _document_overlap_and_matches(record["text"], bf, MARK_NGRAM)
                rows.append(
                    {
                        "id": doc_id,
                        "contaminated": bool(matched),
                        "max_overlap": score,
                        "matched_hashes": matched,
                    }
                )
                if not matched:
                    continue
                n_flagged += 1
                flagged = {
                    "id": doc_id,
                    "text": record["text"],
                    "max_overlap": score,
                    "matched_hashes": matched,
                }
                if len(reservoir) < FLAGGED_SAMPLE_PER_FILE:
                    reservoir.append(flagged)
                elif (j := rng.randrange(n_flagged)) < FLAGGED_SAMPLE_PER_FILE:
                    reservoir[j] = flagged
            if reservoir:
                _write_parquet(
                    _attributes_path(p, input_path, "flagged_sample"),
                    pa.Table.from_pylist(reservoir, schema=_FLAGGED_SCHEMA),
                )
            # Written last: an existing main file means the input is fully marked.
            _write_parquet(_attributes_path(p, input_path), pa.Table.from_pylist(rows, schema=_ATTR_SCHEMA))
            counters.pipeline.update_counter("decon/docs", len(rows))
            counters.pipeline.update_counter("decon/candidates", n_flagged)
            yield {"file": input_path, "docs": len(rows), "candidates": n_flagged}

    return run


def mark(pool: str, reference: str, id_field: str, max_workers: int, part: int, num_parts: int) -> None:
    """Mark every doc against *reference*'s ``MARK_EVAL_SET`` bloom with no drop set and one required phrase.

    A Zephyr pool holds at most 1,000 Iris workers, so the pool is marked as ``num_parts`` disjoint
    jobs (``part`` in ``[0, num_parts)``). Files whose attributes already exist are skipped, so a
    restarted part resumes.
    """
    p = _paths(pool)
    done = {os.path.basename(str(m)) for m in StoragePath(f"{p['attributes']}/outputs/main/*.parquet").glob()}
    files = [
        f for f in _input_files(p["input"])[part::num_parts] if os.path.basename(_attributes_path(p, f)) not in done
    ]
    logger.info("mark part %d/%d: %d files left (%d done overall)", part, num_parts, len(files), len(done))
    if not files:
        return
    # The full-val bloom is ~1.5 GB; a worker holds it once (decon_v4._load_bloom caches per process).
    resources = ResourceConfig(cpu=2, ram="8g", disk=STREAMING_WORKER_DISK)
    ctx = ZephyrContext(name=f"decon-8m-mark-{part}", resources=resources, max_workers=max_workers)
    outcome = ctx.execute(
        Dataset.from_list(files).map_shard(_mark_shard(pool, reference, id_field)), map_task_resources=resources
    )
    logger.info("mark part %d/%d: %s", part, num_parts, outcome.counters)


# ---- scoring shared by audit and filter -----------------------------------------------------------


class _WithoutDrops:
    """The bloom minus the drop set: a boilerplate phrase reads as "not an eval phrase"."""

    def __init__(self, bf: dupekit.Bloom, drop_hashes: frozenset[int]):
        self.bf, self.drop_hashes = bf, drop_hashes

    def __contains__(self, h: object) -> bool:
        return h not in self.drop_hashes and h in self.bf


def removal_matches(
    text: str, bf: dupekit.Bloom, drop_hashes: frozenset[int], scoring: Scoring = Scoring.V4
) -> list[int]:
    """Matched eval phrases that remove *text* under the hero rule (empty: keep the doc).

    Both scorings only shrink the mark's matches (subset bloom, more drops), so every option stays
    within the mark's candidates.
    """
    if scoring is Scoring.V4:
        return _document_overlap_and_matches(text, bf, FILTER_NGRAM, drop_hashes)[1]
    return _document_overlap_and_matches(text, _WithoutDrops(bf, drop_hashes), FILTER_NGRAM)[1]


def _matched_paragraphs(text: str, matched: set[int]) -> list[tuple[bool, str]]:
    """``(is_short_exact, paragraph)`` for each paragraph of *text* with a phrase in *matched*."""
    hits = []
    for para in _iter_paragraphs(text, FILTER_NGRAM.paragraph_delimiter):
        tokens = para.split()
        short = _short_exact_feature_from_tokens(tokens, FILTER_NGRAM.ngram_length)
        features = (
            [short] if short else list(_extract_token_ngrams(tokens, FILTER_NGRAM.ngram_length, FILTER_NGRAM.stride))
        )
        if any(_bloom_hash(f) in matched for f in features):
            hits.append((short is not None, para.strip()))
    return hits


# ---- audit ----------------------------------------------------------------------------------------

_audit_state: dict = {}


def _init_audit_worker(bloom_path: str, drop_hashes: frozenset[int], scoring: Scoring) -> None:
    _audit_state["bf"] = _load_bloom(bloom_path)
    _audit_state["drop"] = drop_hashes
    _audit_state["scoring"] = scoring


def _audit_rows(path: str) -> list[dict]:
    rows = []
    for r in _read_parquet(path).to_pylist():
        # ``file`` lets audit weight each sampled file by its true candidate count.
        matched = removal_matches(r["text"], _audit_state["bf"], _audit_state["drop"], _audit_state["scoring"])
        hits = _matched_paragraphs(r["text"], set(matched))
        rows.append(
            {
                "id": r["id"],
                "file": os.path.basename(path),
                "removed": bool(matched),
                "features": len(matched),
                "short_exact_only": bool(hits) and all(short for short, _ in hits),
                "trigger": max((para for _, para in hits), key=len, default="")[:2000],
                "chars": len(r["text"]),
                "text": r["text"],
            }
        )
    return rows


def _candidate_count(path: str) -> int:
    return pc.sum(_read_parquet(path).column("contaminated").cast(pa.int64())).as_py() or 0


def audit(
    pool: str,
    n_files: int,
    eval_set: EvalSet,
    drop_sets: DropSets,
    scoring: Scoring = Scoring.V4,
    extra_min_df: int | None = None,
    pool_min_df: int | None = None,
    code_min_df: int | None = None,
) -> None:
    """Re-score a sample of mark candidates under the hero rule and estimate pool-wide removals.

    Reads the mark's flagged-doc sample (up to 8 candidates per pool file) from ``n_files`` random
    files that have candidates. Each sampled file is weighted by its true candidate count, so
    files with many candidates are not under-represented. Writes
    ``decon_v4/audit-<eval_set>-<drop_sets>.json`` and ``audit_sample-…parquet`` (removed docs with
    text and the triggering paragraph) for review.
    """
    p = _paths(pool)
    attrs = sorted(str(m) for m in StoragePath(f"{p['attributes']}/outputs/main/*.parquet").glob())
    with concurrent.futures.ThreadPoolExecutor(MANIFEST_READ_THREADS) as ex:
        per_file = dict(zip((os.path.basename(a) for a in attrs), ex.map(_candidate_count, attrs), strict=True))
    flagged = sorted(str(m) for m in StoragePath(f"{p['attributes']}/outputs/flagged_sample/*.parquet").glob())
    parts = random.Random(20261020).sample(flagged, min(n_files, len(flagged)))
    with concurrent.futures.ProcessPoolExecutor(
        16,
        initializer=_init_audit_worker,
        initargs=(
            _bloom_path(pool, eval_set),
            _drop_hashes(pool, eval_set, drop_sets, extra_min_df, pool_min_df, code_min_df),
            scoring,
        ),
    ) as ex:
        candidates = [r for part in ex.map(_audit_rows, parts) for r in part]
    rows = [r for r in candidates if r["removed"]]
    by_file: dict[str, list[dict]] = {}
    for r in candidates:
        by_file.setdefault(r["file"], []).append(r)
    scale = len(flagged) / len(parts)
    est_docs = est_chars = 0.0
    for f, rs in by_file.items():
        est_docs += scale * per_file[f] * sum(r["removed"] for r in rs) / len(rs)
        est_chars += scale * per_file[f] * sum(r["chars"] for r in rs if r["removed"]) / len(rs)
    report = {
        "eval_set": str(eval_set),
        "drop_sets": str(drop_sets),
        "scoring": str(scoring),
        "extra_drop_min_df": extra_min_df,
        "pool_drop_min_df": pool_min_df,
        "code_drop_min_df": code_min_df,
        "min_matched_features": MIN_MATCHED_FEATURES,
        "pool_files": len(attrs),
        "files_with_candidates": len(flagged),
        "pool_candidates": sum(per_file.values()),
        "candidates_audited": len(candidates),
        "removed": len(rows),
        "removed_short_exact_only": sum(r["short_exact_only"] for r in rows),
        "removed_mean_chars": sum(r["chars"] for r in rows) / max(len(rows), 1),
        "est_removed_docs": est_docs,
        "est_removed_chars": est_chars,
        "removed_features_histogram": dict(sorted(Counter(min(r["features"], 10) for r in rows).items())),
    }
    name = _variant_name(eval_set, drop_sets, scoring, extra_min_df, pool_min_df, code_min_df)
    with StoragePath(f"{p['decon']}/audit-{name}.json").open("w") as fh:
        json.dump(report, fh, indent=1)
    sample_rows = random.Random(0).sample(rows, min(2_000, len(rows)))
    _write_parquet(f"{p['decon']}/audit_sample-{name}.parquet", pa.Table.from_pylist(sample_rows))
    logger.info("audit: %s", report)


# ---- filter ---------------------------------------------------------------------------------------

_REMOVED_SCHEMA = pa.schema(
    [
        ("doc_id", pa.string()),
        ("url", pa.string()),
        ("snapshot", pa.string()),
        ("chars", pa.int64()),
        ("matched_hashes", pa.list_(pa.uint64())),
        ("source_file", pa.string()),
    ]
)


def _filter_shard(pool: str, reference: str, id_field: str, eval_set: EvalSet, drop_hashes: frozenset[int], extras: str):
    p = _paths(pool)
    f = _filter_paths(pool, eval_set, extras)

    def run(paths: Iterator[str], shard: ShardInfo) -> Iterator[dict]:
        bf = _load_bloom(_bloom_path(reference, eval_set))
        for input_path in paths:
            table = _read_parquet(_attributes_path(p, input_path)).select(["id", "contaminated"])
            candidates = {r["id"] for r in table.to_pylist() if r["contaminated"]}
            name = os.path.basename(input_path)
            removed = []
            kept = n = kept_chars = removed_chars = seen_candidates = 0
            with StoragePath(f"{f['output']}/{name}").open("wb") as raw, gzip.open(raw, "wt", encoding="utf-8") as out:
                for row, record in enumerate(_read_jsonl(input_path)):
                    n += 1
                    doc_id = _doc_id(record, id_field, row)
                    matched: list[int] = []
                    if doc_id in candidates:
                        seen_candidates += 1
                        matched = removal_matches(record["text"], bf, drop_hashes)
                    if not matched:
                        out.write(json.dumps(record, ensure_ascii=False) + "\n")
                        kept += 1
                        kept_chars += len(record["text"])
                        continue
                    removed_chars += len(record["text"])
                    removed.append(
                        {
                            "doc_id": doc_id,
                            "url": record.get("url"),
                            "snapshot": record.get("snapshot"),
                            "chars": len(record["text"]),
                            "matched_hashes": matched,
                            "source_file": name,
                        }
                    )
            if n != table.num_rows:
                raise RuntimeError(f"{input_path}: {n} docs but {table.num_rows} attribute rows")
            if seen_candidates != len(candidates):
                raise RuntimeError(f"{input_path}: {len(candidates)} candidate ids but {seen_candidates} seen")
            _write_parquet(
                f"{f['removed_parts']}/{name.removesuffix(INPUT_SUFFIX)}.parquet",
                pa.Table.from_pylist(removed, schema=_REMOVED_SCHEMA),
            )
            for key, value in (
                ("decon/candidates", len(candidates)),
                ("decon/docs_in", n),
                ("decon/docs_kept", kept),
                ("decon/docs_removed", len(removed)),
                ("decon/chars_kept", kept_chars),
                ("decon/chars_removed", removed_chars),
            ):
                counters.pipeline.update_counter(key, value)
            yield {"file": name, "docs": n, "removed": len(removed)}

    return run


def filter_pool(
    pool: str,
    reference: str,
    id_field: str,
    max_workers: int,
    eval_set: EvalSet,
    drop_sets: DropSets,
    pool_min_df: int | None = None,
    code_min_df: int | None = None,
) -> None:
    """Write the decontaminated copy, removing the mark candidates the hero rule still removes.

    The bloom and every drop set come from *reference* (the pool itself, or the 8M pool when
    decontaminating a subset of it with the 8M run's frozen boilerplate lists).
    """
    extras = _extras_suffix(pool_min_df, code_min_df)
    p, f = _paths(pool), _filter_paths(pool, eval_set, extras)
    files = _input_files(p["input"])
    # A file's sidecar is written after its output, so an existing sidecar means the file is done.
    done = {os.path.basename(str(m)) for m in StoragePath(f"{f['removed_parts']}/*.parquet").glob()}
    todo = [x for x in files if f"{os.path.basename(x).removesuffix(INPUT_SUFFIX)}.parquet" not in done]
    logger.info("filter %s: %d of %d files left", eval_set, len(todo), len(files))
    if todo:
        drop_hashes = _drop_hashes(reference, eval_set, drop_sets, pool_min_df=pool_min_df, code_min_df=code_min_df)
        ctx_name = f"decon-8m-filter-{eval_set}"
        resources = ResourceConfig(cpu=1, ram="8g", disk=STREAMING_WORKER_DISK)
        ctx = ZephyrContext(name=ctx_name, resources=resources, max_workers=max_workers)
        ctx.execute(
            Dataset.from_list(todo).map_shard(_filter_shard(pool, reference, id_field, eval_set, drop_hashes, extras))
        )
    totals = _filter_totals(pool, eval_set, len(files), extras)
    totals.update(
        files=len(files),
        eval_set=str(eval_set),
        drop_sets=str(drop_sets),
        feature_filter_version=4,
        min_matched_features=MIN_MATCHED_FEATURES,
        pool_drop_min_df=pool_min_df,
        code_drop_min_df=code_min_df,
        reference_pool=reference,
    )
    with StoragePath(f["summary"]).open("w") as fh:
        json.dump(totals, fh, indent=1)
    logger.info("filter: %s", totals)


def _sidecar_totals(path: str) -> tuple[int, int]:
    table = _read_parquet(path).select(["chars"])
    return table.num_rows, pc.sum(table.column("chars")).as_py() or 0


def _filter_totals(pool: str, eval_set: EvalSet, n_files: int, extras: str = "") -> dict:
    """Pool-wide kept/removed counts from every file's sidecar and the dedup stats of the input pool."""
    parts = sorted(
        str(m) for m in StoragePath(f"{_filter_paths(pool, eval_set, extras)['removed_parts']}/*.parquet").glob()
    )
    if len(parts) != n_files:
        raise RuntimeError(f"{len(parts)} removed-doc sidecars for {n_files} input files")
    with concurrent.futures.ThreadPoolExecutor(MANIFEST_READ_THREADS) as ex:
        per_file = list(ex.map(_sidecar_totals, parts))
    docs_in, chars_in = _c075_pool_totals(pool)
    docs_removed = sum(n for n, _ in per_file)
    chars_removed = sum(c for _, c in per_file)
    return {
        "decon/docs_in": docs_in,
        "decon/docs_removed": docs_removed,
        "decon/docs_kept": docs_in - docs_removed,
        "decon/chars_removed": chars_removed,
        "decon/chars_kept": chars_in - chars_removed,
    }


def _c075_pool_totals(pool: str) -> tuple[int, int]:
    """Documents and characters in ``{pool}/deduped_c075``, from whichever dedup driver built it.

    rdedup pools (the 8M run, the DCLM pools) write ``stats/rdedup_stats.json``; a tree re-judged by
    ``reapply_verified_dedup`` writes ``survival_c075/survival.json``, whose survivors are its documents
    minus the c075 removals. A pool whose dedup driver records neither (the Resiliparse baseline) is
    counted by the ``pool-totals`` step.
    """
    rdedup, survival = StoragePath(f"{pool}/stats/rdedup_stats.json"), StoragePath(f"{pool}/survival_c075/survival.json")
    counted = StoragePath(_paths(pool)["pool_totals"])
    if rdedup.exists():
        with rdedup.open("r") as fh:
            stats = json.load(fh)["c075"]
        return stats["docs"], stats["chars"]
    if survival.exists():
        with survival.open("r") as fh:
            stats = json.load(fh)
        return stats["docs"] - stats["c075_removed_docs"], stats["chars"] - stats["c075_removed_chars"]
    if counted.exists():
        with counted.open("r") as fh:
            stats = json.load(fh)
        return stats["docs"], stats["chars"]
    raise FileNotFoundError(f"{pool} has none of {rdedup}, {survival}, {counted} (run pool-totals)")


def _count_shard(paths: Iterator[str], shard: ShardInfo) -> Iterator[dict]:
    for input_path in paths:
        docs = chars = 0
        for record in _read_jsonl(input_path):
            docs += 1
            chars += len(record["text"])
        yield {"file": input_path, "docs": docs, "chars": chars}


def pool_totals(pool: str, max_workers: int) -> None:
    """Count the documents and characters of ``{pool}/deduped_c075`` into ``decon_v4/pool_totals.json``."""
    p = _paths(pool)
    files = _input_files(p["input"])
    resources = ResourceConfig(cpu=1, ram="4g", disk=STREAMING_WORKER_DISK)
    ctx = ZephyrContext(name="decon-8m-pool-totals", resources=resources, max_workers=max_workers)
    per_file = {r["file"]: r for r in ctx.execute(Dataset.from_list(files).map_shard(_count_shard)).results}
    if set(per_file) != set(files):
        raise RuntimeError(f"counted {len(per_file)} files of {len(files)}")
    totals = {
        "files": len(files),
        "docs": sum(r["docs"] for r in per_file.values()),
        "chars": sum(r["chars"] for r in per_file.values()),
    }
    with StoragePath(p["pool_totals"]).open("w") as fh:
        json.dump(totals, fh, indent=1)
    logger.info("pool-totals: %s", totals)


# ---- manifest -------------------------------------------------------------------------------------

_EVAL_ID_RE = re.compile(r"^(?P<name>.+?)(?:-(?:test|validation|train|dev))?-(?:\d+|[0-9a-f]{16,})$")


def eval_name(eval_id: str) -> str:
    """Eval name of a corpus record id: ``aa_lcr-1`` -> ``aa_lcr``, ``mmlu-test-3`` -> ``mmlu``,
    ``hle-66b2c7c9795022550abb176b`` -> ``hle``."""
    m = _EVAL_ID_RE.match(eval_id)
    return m.group("name") if m else eval_id


def manifest(pool: str, reference: str, eval_set: EvalSet, extras: str = "") -> None:
    """Concatenate one filter run's removed-doc sidecars, name the matched evals, write its export.json."""
    p, f = _paths(pool), _filter_paths(pool, eval_set, extras)
    r = _paths(reference)
    parts = sorted(str(m) for m in StoragePath(f"{f['removed_parts']}/*.parquet").glob())
    # One small sidecar per pool file (~275k); read them concurrently.
    with concurrent.futures.ThreadPoolExecutor(MANIFEST_READ_THREADS) as ex:
        tables = list(ex.map(_read_parquet, parts))
    removed = pa.concat_tables(tables) if tables else _REMOVED_SCHEMA.empty_table()
    # The eval hash index has ~100M rows; keep only the rows for hashes a removed doc matched.
    wanted = pc.unique(pc.list_flatten(removed.column("matched_hashes")))
    evals_of: dict[int, set[str]] = {}
    with StoragePath(f["summary"]).open("r") as fh:
        summary = json.load(fh)
    indexes = [r["index"], r["val_index"]] if eval_set == EvalSet.FULL_VAL else [r["index"]]
    for index in indexes:
        with StoragePath(index).open("rb") as fh:
            for batch in pq.ParquetFile(fh).iter_batches(columns=["hash", "eval_id"], batch_size=INDEX_BATCH_ROWS):
                hits = batch.filter(pc.is_in(batch.column("hash"), value_set=wanted))
                for h, eval_id in zip(hits.column("hash").to_pylist(), hits.column("eval_id").to_pylist(), strict=True):
                    evals_of.setdefault(h, set()).add(eval_name(eval_id))
    matched_evals = [
        sorted({e for h in hashes for e in evals_of.get(h, ())})
        for hashes in removed.column("matched_hashes").to_pylist()
    ]
    removed = removed.append_column("matched_evals", pa.array(matched_evals, pa.list_(pa.string())))
    _write_parquet(f["removed"], removed)
    export = {
        "export_dataset": f["output"],
        "do_not_export": p["input"],
        "removed_docs": f["removed"],
        "method": (
            f"Marin decontamination v4 (hero run rule): {summary['eval_set']} eval set, word 13-grams, "
            f"paragraph overlap >= 0.5 with >= {summary['min_matched_features']} distinct phrases, "
            f"{summary['drop_sets']} boilerplate drop sets"
            + (
                f", plus phrases in >= {summary['pool_drop_min_df']} pool docs across 3+ crawls"
                if summary.get("pool_drop_min_df")
                else ""
            )
            + (
                f", plus phrases in >= {summary['code_drop_min_df']} StarCoderData files"
                if summary.get("code_drop_min_df")
                else ""
            )
        ),
        "summary": summary,
    }
    with StoragePath(f["run_export"]).open("w") as fh:
        json.dump(export, fh, indent=1)
    logger.info("manifest %s: %d removed docs -> %s", eval_set, removed.num_rows, f["removed"])


def export(pool: str, eval_set: EvalSet, extras: str = "") -> None:
    """Point the pool's ``EXPORT.json`` at the chosen decontaminated copy (the one to share)."""
    with StoragePath(_filter_paths(pool, eval_set, extras)["run_export"]).open("r") as fh:
        chosen = fh.read()
    with StoragePath(_paths(pool)["export"]).open("w") as fh:
        fh.write(chosen)
    logger.info("EXPORT.json -> %s", json.loads(chosen)["export_dataset"])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "step",
        choices=STEPS,
    )
    ap.add_argument("--pool", default=POOL, help="Pool root (override for smoke runs).")
    ap.add_argument(
        "--reference-pool",
        help="mark/filter/manifest: read the bloom, drop sets and eval index from this pool (default: --pool).",
    )
    ap.add_argument(
        "--id-field",
        default=DEFAULT_ID_FIELD,
        help=f"mark/filter: the record field that identifies a document within its file "
        f"({ROW_INDEX_ID}: its line number).",
    )
    ap.add_argument("--sample-dir", default=SAMPLE_DIR)
    ap.add_argument("--sample-files", type=int, default=SAMPLE_FILES)
    ap.add_argument("--sample-per-file", type=int, default=SAMPLE_PER_FILE)
    ap.add_argument("--audit-files", type=int, default=AUDIT_FILES)
    ap.add_argument("--max-workers", type=int, default=1000)
    ap.add_argument("--part", type=int, default=0, help="mark: which of --num-parts disjoint file subsets.")
    ap.add_argument("--num-parts", type=int, default=1)
    ap.add_argument(
        "--eval-set",
        type=EvalSet,
        choices=list(EvalSet),
        help="audit/filter/manifest/export: required. dropsets: one set (default: all).",
    )
    ap.add_argument("--drop-sets", type=DropSets, choices=list(DropSets), default=DropSets.PER_CRAWL)
    ap.add_argument("--scoring", type=Scoring, choices=list(Scoring), default=Scoring.V4, help="audit only.")
    ap.add_argument(
        "--extra-drop-min-df",
        type=int,
        help="audit only: also ignore phrases in at least this many candidate docs (from candidate-counts).",
    )
    ap.add_argument(
        "--pool-drop-min-df",
        type=int,
        help="Also ignore phrases in at least this many pool docs across 3+ crawls (from pool-reduce).",
    )
    ap.add_argument(
        "--code-drop-min-df",
        type=int,
        help="Also ignore phrases in at least this many StarCoderData files (from code-counts).",
    )
    args = ap.parse_args()
    reference = args.reference_pool or args.pool
    if args.step in ("audit", "filter", "manifest", "export") and args.eval_set is None:
        ap.error(f"{args.step} needs --eval-set")
    if args.step == "sample":
        sample(args.pool, args.sample_dir, args.sample_files, args.sample_per_file, args.max_workers)
    elif args.step == "bloom":
        bloom(args.pool)
    elif args.step == "stage-val":
        stage_val()
    elif args.step == "bloom-val":
        bloom_val(args.pool)
    elif args.step == "dropsets":
        eval_sets = [args.eval_set] if args.eval_set else list(EvalSet)
        dropsets(args.pool, args.sample_dir, args.max_workers, eval_sets)
    elif args.step == "mark":
        mark(args.pool, reference, args.id_field, args.max_workers, args.part, args.num_parts)
    elif args.step == "pool-totals":
        pool_totals(args.pool, args.max_workers)
    elif args.step == "audit":
        audit(
            args.pool,
            args.audit_files,
            args.eval_set,
            args.drop_sets,
            args.scoring,
            args.extra_drop_min_df,
            args.pool_drop_min_df,
            args.code_drop_min_df,
        )
    elif args.step == "filter":
        filter_pool(
            args.pool,
            reference,
            args.id_field,
            args.max_workers,
            args.eval_set,
            args.drop_sets,
            args.pool_drop_min_df,
            args.code_drop_min_df,
        )
    elif args.step == "candidate-counts":
        candidate_counts(args.pool, args.max_workers)
    elif args.step == "pool-counts":
        pool_counts(args.pool, args.max_workers, args.part, args.num_parts)
    elif args.step == "pool-reduce":
        pool_reduce(args.pool)
    elif args.step == "code-counts":
        code_counts(args.pool, args.max_workers)
    elif args.step == "manifest":
        manifest(args.pool, reference, args.eval_set, _extras_suffix(args.pool_drop_min_df, args.code_drop_min_df))
    else:
        export(args.pool, args.eval_set, _extras_suffix(args.pool_drop_min_df, args.code_drop_min_df))


if __name__ == "__main__":
    main()
