# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Restrict the released Atlantic-CC corpus to a WARC manifest and count its docs, chars and llama3 tokens.

The DCLM / Nemotron-CC / FineWeb-Edu baselines on the 10,364-WARC ``dclm_400m_1x`` pool were measured by
filtering each project's *released* corpus down to those WARCs (``experiments/baseline_collection/filter_*``),
so they carry each project's global dedup. Our own 10k corpus was deduped only within the 10k pool. This
script applies the same "filter from what was actually released" procedure to Atlantic-CC
(``release_regroup.py`` output: globally deduped over 8,582,115 WARCs, decontaminated), so the two
numbers become comparable.

Release rows are grouped by source WARC (about seven WARCs per 10,000-row group), so each part file is
scanned cheaply: read the ``warc_path`` column (dictionary-encoded, ~500 bytes per row group), pick the row
groups holding a target WARC, and read ``text`` for those row groups only. Only the crawl prefixes named in
the manifest are visited.

Work units are chunks of ``FILES_PER_CHUNK`` release files; ``--part I/N`` processes every N-th chunk and
writes ``{output}/chunks/chunk-XXXXX.json`` (existing chunks are skipped, so a preempted job resumes).
``--merge`` sums the chunks into ``{output}/summary.json`` with per-kind (clean / contaminated), per-crawl
and per-WARC totals next to the 10k-pool reference numbers.

``--export DEST`` additionally writes the matched clean documents (every release column except
``decon_matches``, with ``record_id`` renamed back to ``doc_id`` and ``crawl`` to ``snapshot`` so the file
matches the 10k deduped trees that ``grid_corpora`` reads) as ``DEST/data-XXXXX-of-NNNNN.jsonl.gz``, one per
chunk; the data file is then the chunk's done marker. The default destination is us-east5, where the grid
label tables and v6e capacity live (about 35 GB compressed, well under a dollar of intra-US egress).

Run in-region (us-central2) on a preemptible v4-8 host used as a CPU box::

    uv run iris --config lib/iris/config/marin.yaml job run --no-wait --enable-extra-resources \\
        --tpu v4-8 --preemptible --region us-central2 --priority interactive --max-retries 5 \\
        --job-name atlantic-subset-10k-p0 -e HF_TOKEN "$HF_TOKEN" \\
        -- python -m experiments.fast_curation.subset_release_to_warcs --part 0/2 --workers 96
    uv run python -m experiments.fast_curation.subset_release_to_warcs --merge
    ... --part 0/2 --workers 96 --export gs://marin-us-east5/documents/baseline_atlantic_cc_released_subset/10364warcs/deduped
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import logging
import multiprocessing as mp
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath
from transformers import AutoTokenizer

from experiments.fast_curation.release_regroup import (
    CC_BUCKET_PREFIX,
    MANIFEST_FILE,
    OUT,
    POOL,
    VERSION,
    WARC_PATH_FIELD,
    Kind,
)
from experiments.fast_curation.tokenize_lpv11 import LLAMA3_TOKENIZER

logger = logging.getLogger(__name__)

RELEASE = f"{OUT}/{VERSION}"
RELEASE_MANIFEST = f"{OUT}/{MANIFEST_FILE}"
DEFAULT_WARC_MANIFEST = os.path.join(os.path.dirname(__file__), "..", "distill", "dclm_400m_1x_warcs.txt")
DEFAULT_OUTPUT = f"{POOL}/stats/subset_dclm_400m_1x_10364"
FILES_PER_CHUNK = 20
WRITE_THREADS = 8
TEXT_FIELD = "text"
DEFAULT_EXPORT = "gs://marin-us-east5/documents/baseline_atlantic_cc_released_subset/10364warcs/deduped"
# Release column -> exported record field; the exported shape matches the fastpipe 10k deduped trees.
EXPORT_COLUMNS = {
    "record_id": "doc_id",
    "url": "url",
    "crawl": "snapshot",
    WARC_PATH_FIELD: WARC_PATH_FIELD,
    "fasttext_score": "fasttext_score",
    "pooled_prob": "pooled_prob",
    "modernbert_prob": "modernbert_prob",
    "exact_copies": "exact_copies",
    "fuzzy_cluster_size": "fuzzy_cluster_size",
    TEXT_FIELD: TEXT_FIELD,
}

# 10k-pool reference corpora, for the summary. Our local-dedup corpus is the fastpipe v2 c075 tree
# (gs://marin-us-east5/documents/baseline_lpv11_fastpipe_v2_deduped/10364warcs/stats_c075/survival.json:
# post-exact docs/chars minus c075 removals; never tokenized exactly). Baselines are the Levanter
# cache stats of the released corpora filtered to the same WARCs.
REFERENCE_10K = {
    "atlantic_pipeline_local_dedup_c075": {
        "docs": 89_622_821 - 7_305_906,
        "chars": 489_311_447_958 - 58_641_367_694,
        "llama3_tokens_est_at_4.302": (489_311_447_958 - 58_641_367_694) / 4.302,
        "llama3_tokens_est_at_4.16": (489_311_447_958 - 58_641_367_694) / 4.16,
    },
    "dclm_baseline_released": {"docs": 5_930_000, "llama3_tokens": 7_330_000_000},
    "nemotron_cc_released": {"docs": 17_760_000, "llama3_tokens": 10_130_000_000},
    "fineweb_edu_released": {"docs": 2_350_000, "llama3_tokens": 2_350_000_000},
    "fineweb_cc_released": {"docs": 41_860_000, "llama3_tokens": 28_000_000_000},
}

# Set once per process (the pool forks after the parent loads them).
_TARGETS: pa.Array | None = None
_TOKENIZER = None
_EXPORT = False


def _load_warc_manifest(path: str) -> list[str]:
    """Release-relative WARC paths (``crawl-data/...``) from a manifest of ``s3://commoncrawl/`` URLs."""
    with open(path) as f:
        lines = [line.strip() for line in f if line.strip()]
    paths = []
    for line in lines:
        if not line.startswith(CC_BUCKET_PREFIX):
            raise ValueError(f"manifest line is not under {CC_BUCKET_PREFIX}: {line!r}")
        paths.append(line.removeprefix(CC_BUCKET_PREFIX))
    return paths


def _crawl_of(warc_path: str) -> str:
    return warc_path.split("/")[1]


def _release_files(release_manifest: dict, crawls: set[str]) -> list[tuple[str, str, str]]:
    """``(crawl, kind, path)`` for every release file of the given crawls, in release order."""
    files = []
    for crawl in sorted(crawls):
        entry = release_manifest["crawls"][crawl]
        for kind in Kind:
            n = entry[kind.value]["files"]
            for i in range(n):
                files.append((crawl, kind.value, f"{RELEASE}/crawl={crawl}/{kind.value}-{i:05d}-of-{n:05d}.parquet"))
    return files


def _chunks(files: list[tuple[str, str, str]]) -> list[list[tuple[str, str, str]]]:
    return [files[i : i + FILES_PER_CHUNK] for i in range(0, len(files), FILES_PER_CHUNK)]


def _load_tokenizer(local_dir: str) -> None:
    global _TOKENIZER
    _TOKENIZER = AutoTokenizer.from_pretrained(local_dir)


def _stage_tokenizer(name: str) -> str:
    """Download the tokenizer once in the parent; workers read the local copy (no Hub calls per worker).

    A private ``cache_dir`` keeps this off the worker VM's shared ``HF_HOME``, which concurrent task
    attempts can leave half-written.
    """
    local_dir = tempfile.mkdtemp(prefix="tokenizer_")
    AutoTokenizer.from_pretrained(name, cache_dir=tempfile.mkdtemp(prefix="hf_cache_")).save_pretrained(local_dir)
    return local_dir


def _count_tokens(texts: list[str]) -> list[int]:
    encodings = _TOKENIZER.backend_tokenizer.encode_batch(texts, add_special_tokens=False)
    return [len(e.ids) for e in encodings]


def _scan_file(crawl: str, kind: str, path: str) -> dict:
    """Per-WARC ``[docs, chars, tokens]`` for the target WARCs in one release file."""
    result: dict = {"path": path, "crawl": crawl, "kind": kind, "row_groups": 0, "row_groups_read": 0, "warcs": {}}
    with StoragePath(path).open("rb") as f:
        pf = pq.ParquetFile(f, pre_buffer=True)
        result["row_groups"] = pf.metadata.num_row_groups
        warcs = pf.read(columns=[WARC_PATH_FIELD]).column(0)
        hits = np.flatnonzero(pc.is_in(warcs, value_set=_TARGETS).to_numpy(zero_copy_only=False))
        if hits.size == 0:
            return result
        ends = np.cumsum([pf.metadata.row_group(i).num_rows for i in range(pf.metadata.num_row_groups)])
        groups = sorted(set(np.searchsorted(ends, hits, side="right").tolist()))
        export = _EXPORT and kind == Kind.CLEAN.value
        columns = list(EXPORT_COLUMNS) if export else [WARC_PATH_FIELD, TEXT_FIELD]
        table = pf.read_row_groups(groups, columns=columns)
    result["row_groups_read"] = len(groups)
    table = table.filter(pc.is_in(table.column(WARC_PATH_FIELD), value_set=_TARGETS))
    warc_col = table.column(WARC_PATH_FIELD).to_pylist()
    texts = table.column(TEXT_FIELD).to_pylist()
    if export:
        result["rows"] = [
            {EXPORT_COLUMNS[name]: value for name, value in zip(EXPORT_COLUMNS, values, strict=True)}
            for values in zip(*(table.column(name).to_pylist() for name in EXPORT_COLUMNS), strict=True)
        ]
    per_warc: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0])
    for warc, text, n_tokens in zip(warc_col, texts, _count_tokens(texts), strict=True):
        entry = per_warc[warc]
        entry[0] += 1
        entry[1] += len(text)
        entry[2] += n_tokens
    result["warcs"] = dict(per_warc)
    return result


def _scan_file_star(args: tuple[str, str, str]) -> dict:
    return _scan_file(*args)


def _chunk_path(output: str, index: int) -> str:
    return f"{output}/chunks/chunk-{index:05d}.json"


def _export_path(export: str, index: int, n_chunks: int) -> str:
    return f"{export}/data-{index:05d}-of-{n_chunks:05d}.jsonl.gz"


def _done_path(output: str, export: str | None, index: int, n_chunks: int) -> str:
    return _export_path(export, index, n_chunks) if export else _chunk_path(output, index)


def _write_export(path: str, files: list[dict]) -> int:
    """Write the chunk's matched clean documents as one jsonl.gz; returns the row count."""
    n = 0
    with StoragePath(path).open("wb") as raw, gzip.open(raw, "wt", encoding="utf-8") as fh:
        for f in files:
            for row in f.pop("rows", []):
                fh.write(json.dumps(row, ensure_ascii=False))
                fh.write("\n")
                n += 1
    return n


def _finish_chunk(output: str, export: str | None, index: int, n_chunks: int, scanned: list[dict]) -> dict:
    """Write a chunk's export shard (if exporting) and then its stats JSON; returns the stats."""
    docs = sum(v[0] for f in scanned for v in f["warcs"].values())
    exported = _write_export(_export_path(export, index, n_chunks), scanned) if export else None
    summary = {
        "chunk": index,
        "files": scanned,
        "docs": docs,
        "exported_docs": exported,
        "row_groups": sum(f["row_groups"] for f in scanned),
        "row_groups_read": sum(f["row_groups_read"] for f in scanned),
    }
    with StoragePath(_chunk_path(output, index)).open("w") as fh:
        json.dump(summary, fh)
    return summary


def run_part(
    output: str, export: str | None, chunks: list[list[tuple[str, str, str]]], part: int, parts: int, workers: int
) -> None:
    """Scan this part's unfinished chunks, keeping every worker busy, and write each chunk as it completes.

    Scanning runs in the process pool; the gzip export writes run in a thread pool so they overlap with
    scanning instead of serialising the part on the parent's single core.
    """
    todo = [
        (i, chunk)
        for i, chunk in enumerate(chunks)
        if i % parts == part and not StoragePath(_done_path(output, export, i, len(chunks))).exists()
    ]
    logger.info("part %d/%d: %d chunks to do (%d files)", part, parts, len(todo), sum(len(c) for _, c in todo))
    files = [f for _, chunk in todo for f in chunk]
    with (
        ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool,
        ThreadPoolExecutor(max_workers=WRITE_THREADS) as writers,
    ):
        results = pool.map(_scan_file_star, files, chunksize=1)
        pending = collections.deque()
        for n, (index, chunk) in enumerate(todo):
            scanned = [next(results) for _ in chunk]
            pending.append((n, index, writers.submit(_finish_chunk, output, export, index, len(chunks), scanned)))
            while len(pending) >= WRITE_THREADS or (pending and pending[0][2].done()):
                m, idx, fut = pending.popleft()
                summary = fut.result()
                logger.info(
                    "chunk %d (%d/%d): %d docs (%s exported), %d/%d row groups read",
                    idx,
                    m + 1,
                    len(todo),
                    summary["docs"],
                    summary["exported_docs"],
                    summary["row_groups_read"],
                    summary["row_groups"],
                )
        for m, idx, fut in pending:
            summary = fut.result()
            logger.info(
                "chunk %d (%d/%d): %d docs (%s exported)",
                idx,
                m + 1,
                len(todo),
                summary["docs"],
                summary["exported_docs"],
            )


def merge(output: str, n_chunks: int, targets: list[str]) -> dict:
    """Sum every chunk into summary.json; raises if a chunk is missing."""
    kinds = {k.value: [0, 0, 0] for k in Kind}
    crawls: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0])
    per_warc: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0])
    row_groups = row_groups_read = files = 0
    for index in range(n_chunks):
        with StoragePath(_chunk_path(output, index)).open("r") as fh:
            chunk = json.load(fh)
        row_groups += chunk["row_groups"]
        row_groups_read += chunk["row_groups_read"]
        files += len(chunk["files"])
        for f in chunk["files"]:
            for warc, counts in f["warcs"].items():
                for acc in (kinds[f["kind"]], crawls[f["crawl"]], per_warc[warc]):
                    for j in range(3):
                        acc[j] += counts[j]

    def row(counts: list[int]) -> dict:
        docs, chars, tokens = counts
        return {
            "docs": docs,
            "chars": chars,
            "llama3_tokens": tokens,
            "chars_per_token": chars / tokens if tokens else None,
        }

    total = [sum(k[j] for k in kinds.values()) for j in range(3)]
    target_set = set(targets)
    covered = [w for w in per_warc if w in target_set]
    missing = sorted(target_set - set(per_warc))
    unexpected = sorted(set(per_warc) - target_set)
    if unexpected:
        raise ValueError(f"{len(unexpected)} matched WARCs are not in the manifest, e.g. {unexpected[:3]}")
    summary = {
        "release": RELEASE,
        "tokenizer": LLAMA3_TOKENIZER,
        "warcs_in_manifest": len(targets),
        "warcs_with_docs": len(covered),
        "warcs_without_docs": missing,
        "files_scanned": files,
        "row_groups": row_groups,
        "row_groups_read": row_groups_read,
        "total": row(total),
        "by_kind": {k: row(v) for k, v in kinds.items()},
        "by_crawl": {k: row(v) for k, v in sorted(crawls.items())},
        "reference_10k": REFERENCE_10K,
        "per_warc": {k: per_warc[k] for k in sorted(per_warc)},
    }
    with StoragePath(f"{output}/summary.json").open("w") as fh:
        json.dump(summary, fh, indent=1)
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--warc-manifest", default=DEFAULT_WARC_MANIFEST)
    ap.add_argument("--output", default=DEFAULT_OUTPUT)
    ap.add_argument("--part", help="I/N: process every N-th chunk starting at I.")
    ap.add_argument("--merge", action="store_true", help="Sum the chunks into summary.json.")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit-chunks", type=int, help="Smoke test: only the first K chunks.")
    ap.add_argument("--tokenizer", default=LLAMA3_TOKENIZER)
    ap.add_argument(
        "--export",
        nargs="?",
        const=DEFAULT_EXPORT,
        help=f"Also write the matched clean documents as jsonl.gz shards under this prefix (default {DEFAULT_EXPORT}).",
    )
    args = ap.parse_args()

    targets = _load_warc_manifest(args.warc_manifest)
    with StoragePath(RELEASE_MANIFEST).open("r") as fh:
        release_manifest = json.load(fh)
    files = _release_files(release_manifest, {_crawl_of(w) for w in targets})
    chunks = _chunks(files)[: args.limit_chunks]
    logger.info(
        "%d target WARCs in %d crawls; %d release files in %d chunks",
        len(targets),
        len({_crawl_of(w) for w in targets}),
        len(files),
        len(chunks),
    )

    if args.merge:
        summary = merge(args.output, len(chunks), targets)
        print(
            json.dumps(
                {
                    k: summary[k]
                    for k in (
                        "warcs_in_manifest",
                        "warcs_with_docs",
                        "files_scanned",
                        "row_groups",
                        "row_groups_read",
                        "total",
                        "by_kind",
                    )
                },
                indent=1,
            )
        )
        return

    global _TARGETS, _EXPORT
    _TARGETS = pa.array(targets, type=pa.string())
    _EXPORT = args.export is not None
    _load_tokenizer(_stage_tokenizer(args.tokenizer))
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    part, parts = (int(x) for x in args.part.split("/"))
    run_part(args.output, args.export, chunks, part, parts, args.workers)


if __name__ == "__main__":
    main()
