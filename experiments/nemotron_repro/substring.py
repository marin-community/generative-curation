# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 4 of the Nemotron-CC reproduction: exact-substring dedup within each eighth of the snapshots.

Nemotron-CC ran google-research/deduplicate-text-datasets (Lee et al., 2022) "over eighths of snapshots":
its 99 snapshots (CC-MAIN-2013-20 .. CC-MAIN-2024-30) in eight contiguous groups (``EIGHTHS``). That tool
GPT-2-tokenizes each document and removes, from every document containing it, every substring of at least
``WINDOW`` tokens that occurs at least twice in the scope (all copies: its README's "repeated twice. So we
remove them both"); the remaining tokens of a document are decoded together, so the text around a removed
span is joined directly. The release pins the parameters: spans deleted from released documents start at
50 GPT-2 tokens (Lee et al.'s default, ``--length-threshold 100`` bytes of uint16 tokens), not the 100 raw
bytes of NVIDIA's later tutorial.

A token is removed exactly when it lies in some ``WINDOW``-token window that occurs at least twice in the
scope, so this counts 64-bit hashes of all windows (``P`` hash-range partitions at a time to bound memory)
instead of building suffix arrays, which need several hundred GB of disk per eighth. Windows never cross a
document boundary, as the tool's separators guarantee.

Reads the documents ``dedup.py`` kept; writes ``{ROOT}/substring/<variant>/<warc key>.jsonl.gz`` (JSONL, which
the classifier runner reads): ``id, url, text, tokens, removed_tokens``. Documents left empty are dropped.
"""

import argparse
import gzip
import json
import logging
import multiprocessing
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for
from transformers import AutoTokenizer

from experiments.fineweb_repro.base import dump_of, pilot_selection, warc_key, warc_paths
from experiments.nemotron_repro.extract import ROOT
from experiments.nemotron_repro.prepare import prepared_url

logger = logging.getLogger(__name__)

WINDOW = 50
TOKENIZER = "gpt2"
# Nemotron-CC's 99 snapshots, CC-MAIN-2013-20 .. CC-MAIN-2024-30 (Common Crawl collinfo.json), split into
# eight contiguous groups; each entry is (first, last). The pool holds dumps through CC-MAIN-2022-49.
EIGHTHS = (
    ("CC-MAIN-2013-20", "CC-MAIN-2015-11"),
    ("CC-MAIN-2015-14", "CC-MAIN-2016-26"),
    ("CC-MAIN-2016-30", "CC-MAIN-2017-34"),
    ("CC-MAIN-2017-39", "CC-MAIN-2018-34"),
    ("CC-MAIN-2018-39", "CC-MAIN-2019-35"),
    ("CC-MAIN-2019-39", "CC-MAIN-2020-50"),
    ("CC-MAIN-2021-04", "CC-MAIN-2022-27"),
    ("CC-MAIN-2022-33", "CC-MAIN-2024-30"),
)
HASH_BASE = np.uint64(0x9E3779B97F4A7C15)  # odd, so invertible mod 2**64
# Each hashing worker holds ~40 bytes per token of its chunk (uint64 temporaries), so 16M-token chunks keep a
# worker under ~1 GB.
CHUNK_TOKENS = 1 << 24
TOKENIZE_BATCH = 10_000


def eighth_of(dump: str) -> int:
    for index, (first, last) in enumerate(EIGHTHS):
        if first <= dump <= last:
            return index
    raise ValueError(f"{dump} is outside Nemotron-CC's snapshots")


def _mix(x: np.ndarray) -> np.ndarray:
    """splitmix64's finalizer, so the polynomial hash's low-entropy bits spread over all 64."""
    x = x ^ (x >> np.uint64(30))
    x = x * np.uint64(0xBF58476D1CE4E5B9)
    x = x ^ (x >> np.uint64(27))
    x = x * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def _power_tables(n: int) -> tuple[np.ndarray, np.ndarray]:
    """``B**m`` and ``B**-m`` (mod 2**64) for m < n."""
    with np.errstate(over="ignore"):
        inverse = np.uint64(pow(int(HASH_BASE), -1, 1 << 64))
        powers = np.concatenate([[np.uint64(1)], np.cumprod(np.full(n - 1, HASH_BASE, dtype=np.uint64))])
        inverse_powers = np.concatenate([[np.uint64(1)], np.cumprod(np.full(n - 1, inverse, dtype=np.uint64))])
    return powers, inverse_powers


# Per-process state for the forked hashing workers: the scope's tokens, offsets, chunks and power tables are
# set in the parent before forking, so workers share them copy-on-write.
_SCOPE: dict = {}


def window_hashes(tokens: np.ndarray) -> np.ndarray:
    """Hash of every ``WINDOW``-token window of ``tokens`` (length ``len(tokens) - WINDOW + 1``).

    Prefix sums of ``t[m] * B**m`` (all mod 2**64) give each window's sum shifted by ``B**i``; multiplying by
    ``B**-i`` makes it position-independent.
    """
    n = len(tokens)
    if "powers" not in _SCOPE or len(_SCOPE["powers"]) < n:
        _SCOPE["powers"], _SCOPE["inverse_powers"] = _power_tables(max(n, WINDOW))
    powers, inverse_powers = _SCOPE["powers"], _SCOPE["inverse_powers"]
    with np.errstate(over="ignore"):
        prefix = np.concatenate([[np.uint64(0)], np.cumsum(tokens.astype(np.uint64) * powers[:n])])
        sums = prefix[WINDOW:] - prefix[:-WINDOW]
        return _mix(sums * inverse_powers[: n - WINDOW + 1])


def _chunk_plan(offsets: np.ndarray) -> list[tuple[int, int]]:
    """Document-aligned (start doc, end doc) chunks of at most ``CHUNK_TOKENS`` tokens (or one document)."""
    chunks = []
    start_doc, num_docs = 0, len(offsets) - 1
    while start_doc < num_docs:
        end_doc = int(np.searchsorted(offsets, offsets[start_doc] + CHUNK_TOKENS, side="right")) - 1
        end_doc = min(max(end_doc, start_doc + 1), num_docs)
        chunks.append((start_doc, end_doc))
        start_doc = end_doc
    return chunks


def _chunk_hashes(index: int) -> tuple[int, int, np.ndarray, np.ndarray, np.ndarray]:
    """(lo, hi, window hashes, valid mask, each window's document end) for chunk ``index``; positions are
    relative to ``lo``. A window is valid when it ends inside the document it starts in."""
    tokens, offsets = _SCOPE["tokens"], _SCOPE["offsets"]
    start_doc, end_doc = _SCOPE["chunks"][index]
    lo, hi = int(offsets[start_doc]), int(offsets[end_doc])
    if hi - lo < WINDOW:
        empty = np.zeros(0, dtype=np.uint64)
        return lo, hi, empty, np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int64)
    hashes = window_hashes(tokens[lo:hi])
    doc_end = np.repeat(offsets[start_doc + 1 : end_doc + 1] - lo, np.diff(offsets[start_doc : end_doc + 1]))
    doc_end = doc_end[: len(hashes)]
    valid = np.arange(len(hashes)) + WINDOW <= doc_end
    return lo, hi, hashes, valid, doc_end


def _in_partition(hashes: np.ndarray) -> np.ndarray:
    partitions = _SCOPE["partitions"]
    if partitions == 1:
        return np.ones(len(hashes), dtype=bool)
    return (hashes >> np.uint64(64 - int(np.log2(partitions)))) == _SCOPE["part"]


def _count_task(index: int) -> np.ndarray:
    _lo, _hi, hashes, valid, _doc_end = _chunk_hashes(index)
    return hashes[valid & _in_partition(hashes)]


def _mark_task(index: int) -> tuple[int, np.ndarray, np.ndarray]:
    """Packed bitsets over chunk ``index``: where a repeated window starts, and where one ends inside its
    document (a window ending at its document's end needs no end mark)."""
    lo, hi, hashes, valid, doc_end = _chunk_hashes(index)
    repeated = _SCOPE["repeated"]
    candidates = np.flatnonzero(valid & _in_partition(hashes))
    values = hashes[candidates]
    found = repeated[np.minimum(np.searchsorted(repeated, values), len(repeated) - 1)] == values
    rel = candidates[found]
    starts = np.zeros(hi - lo, dtype=bool)
    starts[rel] = True
    ends = np.zeros(hi - lo, dtype=bool)
    ends[rel[rel + WINDOW < doc_end[rel]] + WINDOW] = True
    return index, np.packbits(starts), np.packbits(ends)


class Scope:
    """The tokenized documents of one eighth, concatenated, with per-document offsets."""

    def __init__(self, tokens: np.ndarray, offsets: np.ndarray) -> None:
        self.tokens = tokens
        self.offsets = offsets
        self.chunks = _chunk_plan(offsets)
        self.chunk_start_docs = np.array([s for s, _ in self.chunks], dtype=np.int64)
        # Per chunk: packed "repeated window starts here" and "repeated window ends here" bits.
        self.marks: list[tuple[np.ndarray, np.ndarray] | None] = [None] * len(self.chunks)

    def find_repeats(self, partitions: int, workers: int) -> None:
        """Mark every window that occurs at least twice, one hash-range partition at a time."""
        _SCOPE.update(tokens=self.tokens, offsets=self.offsets, chunks=self.chunks, partitions=partitions)
        _SCOPE["powers"], _SCOPE["inverse_powers"] = _power_tables(CHUNK_TOKENS + WINDOW)
        context = multiprocessing.get_context("fork")
        for part in range(partitions):
            _SCOPE["part"] = part
            with context.Pool(workers) as pool:
                selected = list(pool.imap_unordered(_count_task, range(len(self.chunks))))
            values, counts = np.unique(np.concatenate(selected), return_counts=True)
            del selected
            _SCOPE["repeated"] = values[counts >= 2]
            del values, counts
            logger.info("partition %d/%d: %d repeated windows", part + 1, partitions, len(_SCOPE["repeated"]))
            if len(_SCOPE["repeated"]) == 0:
                continue
            with context.Pool(workers) as pool:
                for index, starts, ends in pool.imap_unordered(_mark_task, range(len(self.chunks))):
                    previous = self.marks[index]
                    self.marks[index] = (
                        (starts, ends) if previous is None else (previous[0] | starts, previous[1] | ends)
                    )

    def removed(self, doc: int) -> np.ndarray | None:
        """Boolean mask of the document's removed tokens, or None when nothing is removed."""
        chunk = int(np.searchsorted(self.chunk_start_docs, doc, side="right")) - 1
        marks = self.marks[chunk]
        if marks is None:
            return None
        base = int(self.offsets[self.chunks[chunk][0]])
        r0, r1 = int(self.offsets[doc]) - base, int(self.offsets[doc + 1]) - base
        if r1 == r0:
            return None
        starts = np.unpackbits(marks[0][r0 // 8 : (r1 + 7) // 8])[r0 % 8 : r0 % 8 + (r1 - r0)]
        if not starts.any():
            return None
        ends = np.unpackbits(marks[1][r0 // 8 : (r1 + 7) // 8])[r0 % 8 : r0 % 8 + (r1 - r0)]
        return np.cumsum(starts.astype(np.int16) - ends.astype(np.int16)) > 0


def _dictionary_mask(column: pa.ChunkedArray, values: pa.Array) -> pa.ChunkedArray:
    """Rows of a dictionary-encoded column whose value is in ``values``."""
    return pa.chunked_array(
        [pc.is_in(chunk.dictionary, value_set=values).take(chunk.indices) for chunk in column.chunks], type=pa.bool_()
    )


def kept_ids_by_warc(variant: str, dedup_name: str, keys: set[str]) -> dict[str, set[str]]:
    """IDs ``dedup.py`` kept, for the WARCs in ``keys`` only (the whole pool's would take ~20 GB as Python sets)."""
    fs, path = filesystem_for(f"{ROOT}/dedup/{variant}/{dedup_name}.parquet")
    with fs.open(path, "rb") as f:
        dedup = pq.read_table(f, columns=["warc_key", "id", "status"])
    # Match dictionary entries, then map through the codes: decoding 150M WARC keys alone would take ~14 GB.
    mask = pc.and_(
        _dictionary_mask(dedup["warc_key"], pa.array(sorted(keys))),
        _dictionary_mask(dedup["status"], pa.array(["kept"])),
    )
    kept = dedup.filter(mask)
    del dedup, mask
    kept_ids: dict[str, set[str]] = defaultdict(set)
    for key, doc_id in zip(kept["warc_key"].cast(pa.string()).to_pylist(), kept["id"].to_pylist(), strict=True):
        kept_ids[key].add(doc_id)
    return kept_ids


def read_kept(variant: str, warc_path: str, ids: set[str]) -> pa.Table:
    fs, path = filesystem_for(prepared_url(variant, warc_path))
    with fs.open(path, "rb") as f:
        table = pq.read_table(f, columns=["id", "url", "text"])
    return table.filter(pa.array([i in ids for i in table["id"].to_pylist()]))


def tokenize(tokenizer, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(uint16 tokens, per-document lengths), in batches so no full list of Python ints is ever held."""
    parts, lengths = [], []
    for start in range(0, len(texts), TOKENIZE_BATCH):
        for ids in tokenizer(texts[start : start + TOKENIZE_BATCH], add_special_tokens=False)["input_ids"]:
            parts.append(np.asarray(ids, dtype=np.uint16))
            lengths.append(len(ids))
    tokens = np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint16)
    return tokens, np.asarray(lengths, dtype=np.int64)


_WORKER: dict = {}


def _init_worker() -> None:
    _WORKER["tokenizer"] = AutoTokenizer.from_pretrained(TOKENIZER)


def _tokenize_warc(variant: str, warc_path: str, ids: set[str]) -> tuple[np.ndarray, np.ndarray]:
    table = read_kept(variant, warc_path, ids)
    return tokenize(_WORKER["tokenizer"], table["text"].to_pylist())


def _write_warc(task: tuple[str, str, int, int]) -> dict:
    """Write one WARC's documents with their repeated spans removed (a forked worker; ``_SCOPE`` holds the
    scope, kept IDs and tokenizer)."""
    variant, warc_path, first_doc, count = task
    scope, tokenizer = _SCOPE["scope"], _SCOPE["tokenizer"]
    table = read_kept(variant, warc_path, _SCOPE["kept_ids"][warc_key(warc_path)])
    if table.num_rows != count:
        raise RuntimeError(f"{warc_key(warc_path)}: {table.num_rows} kept documents on re-read, {count} before")
    totals = {"removed_tokens": 0, "emptied": 0}
    rows = []
    columns = (table["id"].to_pylist(), table["url"].to_pylist(), table["text"].to_pylist())
    for doc, (doc_id, url, text) in enumerate(zip(*columns, strict=True), start=first_doc):
        lo, hi = int(scope.offsets[doc]), int(scope.offsets[doc + 1])
        removed = scope.removed(doc)
        n_removed = 0
        if removed is not None:
            n_removed = int(removed.sum())
            text = tokenizer.decode(scope.tokens[lo:hi][~removed].tolist())
        totals["removed_tokens"] += n_removed
        if not text:
            totals["emptied"] += 1
            continue
        rows.append({"id": doc_id, "url": url, "text": text, "tokens": hi - lo, "removed_tokens": n_removed})
    fs, path = filesystem_for(f"{ROOT}/substring/{variant}/{warc_key(warc_path)}.jsonl.gz")
    with fs.open(path, "wb") as f, gzip.open(f, "wt", encoding="utf-8") as g:
        for row in rows:
            g.write(json.dumps(row, ensure_ascii=False) + "\n")
    return totals


def dedup_eighth(
    variant: str, warcs: list[str], kept_ids: dict[str, set[str]], partitions: int, tokenizer, workers: int
) -> dict:
    with ProcessPoolExecutor(workers, initializer=_init_worker) as pool:
        results = list(pool.map(_tokenize_warc, [variant] * len(warcs), warcs, [kept_ids[warc_key(w)] for w in warcs]))
    lengths = [doc_lengths for _, doc_lengths in results]
    docs_per_warc = [len(x) for x in lengths]
    # Filled part by part, freeing each, so the peak is one copy of the tokens rather than two.
    tokens = np.empty(sum(len(t) for t, _ in results), dtype=np.uint16)
    position = 0
    for i, (part, _) in enumerate(results):
        tokens[position : position + len(part)] = part
        position += len(part)
        results[i] = None
    del results
    offsets = np.concatenate([[0], np.cumsum(np.concatenate(lengths))])
    logger.info("%d documents, %d tokens", len(offsets) - 1, len(tokens))
    scope = Scope(tokens, offsets)
    scope.find_repeats(partitions, workers)

    totals = {"documents": int(len(offsets) - 1), "tokens": len(tokens), "removed_tokens": 0, "emptied": 0}
    first_docs = np.concatenate([[0], np.cumsum(docs_per_warc)])[:-1]
    tasks = [(variant, w, int(d), n) for w, d, n in zip(warcs, first_docs, docs_per_warc, strict=True)]
    _SCOPE.update(scope=scope, kept_ids=kept_ids, tokenizer=tokenizer)
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for done, result in enumerate(pool.imap_unordered(_write_warc, tasks), start=1):
            for k, v in result.items():
                totals[k] += v
            if done % 100 == 0:
                logger.info("wrote %d/%d WARCs", done, len(tasks))
    return totals


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="s2408")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--dedup-name", required=True, help="dedup.py output name")
    parser.add_argument("--eighths", type=int, nargs="+", default=list(range(len(EIGHTHS))))
    parser.add_argument("--partitions", type=int, default=1, help="hash-range passes (power of two)")
    parser.add_argument("--workers", type=int, default=8, help="tokenizer processes, one WARC each")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
    warcs = pilot_selection(warc_paths()) if args.pilot else warc_paths()
    by_eighth: dict[int, list[str]] = defaultdict(list)
    for w in warcs:
        by_eighth[eighth_of(dump_of(w))].append(w)
    kept_ids = kept_ids_by_warc(args.variant, args.dedup_name, {warc_key(w) for i in args.eighths for w in by_eighth[i]})
    summary = {}
    for index in args.eighths:
        if not by_eighth[index]:
            continue
        logger.info("eighth %d (%s .. %s): %d WARCs", index, *EIGHTHS[index], len(by_eighth[index]))
        summary[index] = dedup_eighth(args.variant, by_eighth[index], kept_ids, args.partitions, tokenizer, args.workers)
        logger.info("eighth %d: %s", index, summary[index])
    fs, path = filesystem_for(
        f"{ROOT}/substring/{args.variant}/summary_{args.dedup_name}_{'_'.join(map(str, args.eighths))}.json"
    )
    with fs.open(path, "w") as f:
        f.write(json.dumps(summary, indent=1))


if __name__ == "__main__":
    # Parallelism is one process per WARC; the tokenizers library would otherwise size its thread pool to the
    # host's cores, not the task's CPU allocation.
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["RAYON_NUM_THREADS"] = "1"
    # CPU jobs share TPU hosts with their Iris workers; at nice 19 a busy fleet cannot starve them.
    os.nice(19)
    main()
