# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 3 of the Nemotron-CC reproduction: global exact, then fuzzy, document dedup over the pool.

Nemotron-CC ran NeMo Curator's ``ExactDuplicates`` (MD5 of the text) and then global ``FuzzyDuplicates``
(MinHash LSH; NVIDIA's tutorial: character 24-grams, 20 bands x 13 hashes, seed 10, no false-positive
check, so documents sharing any band bucket are duplicates and connected components are clusters). Each
removes all but one document of a group; here the kept one is the first in pool order (sorted WARC paths,
then record order), as NeMo Curator's ``deduplicate_groups`` keeps a group's first row.

Reads ``prepared/<variant>/*.parquet`` (``md5`` and ``band00..band19``; one band column at a time) and
writes ``{ROOT}/dedup/<variant>/<name>.parquet`` with one row per document: ``warc_key, id, status``
(``kept``, ``exact_dup``, ``fuzzy_dup``) and ``cluster`` (the fuzzy component's first document index).
"""

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from experiments.fineweb_repro.base import pilot_selection, warc_key, warc_paths
from experiments.nemotron_repro.extract import ROOT
from experiments.nemotron_repro.prepare import MINHASH_BANDS, band_column, prepared_url

logger = logging.getLogger(__name__)

STATUSES = ("kept", "exact_dup", "fuzzy_dup")


def read_columns(variant: str, warcs: list[str], columns: list[str]) -> list[pa.Table]:
    def read(warc_path: str) -> pa.Table:
        fs, path = filesystem_for(prepared_url(variant, warc_path))
        with fs.open(path, "rb") as f:
            return pq.read_table(f, columns=columns)

    with ThreadPoolExecutor(32) as pool:
        return list(pool.map(read, warcs))


def md5_keys(tables: list[pa.Table]) -> np.ndarray:
    """The ``md5`` column of every table as one array of 16-byte keys."""
    parts = []
    for t in tables:
        array = t["md5"].combine_chunks()
        data = np.frombuffer(array.buffers()[1], dtype=np.uint8)
        parts.append(data[array.offset * 16 : (array.offset + len(array)) * 16])
    return np.concatenate(parts).view(np.dtype((np.void, 16)))


def first_of_groups(keys: np.ndarray) -> np.ndarray:
    """Boolean mask: True for the first occurrence of each distinct key."""
    _, first = np.unique(keys, return_index=True)
    mask = np.zeros(len(keys), dtype=bool)
    mask[first] = True
    return mask


def band_edges(values: np.ndarray, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Chain edges between consecutive members of each equal-value run (enough for connectivity)."""
    order = np.argsort(values, kind="stable")
    v, n = values[order], nodes[order]
    same = v[1:] == v[:-1]
    return n[:-1][same], n[1:][same]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="s2408")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--name", required=True)
    args = parser.parse_args()

    warcs = pilot_selection(warc_paths()) if args.pilot else warc_paths()
    meta = read_columns(args.variant, warcs, ["id", "md5"])
    counts = np.array([t.num_rows for t in meta])
    total = int(counts.sum())
    exact_kept = first_of_groups(md5_keys(meta))
    survivors = np.flatnonzero(exact_kept)
    logger.info("%d documents, %d after exact dedup", total, len(survivors))

    sources, targets = [], []
    for band in range(MINHASH_BANDS):
        column = band_column(band)
        values = np.concatenate([t[column].to_numpy() for t in read_columns(args.variant, warcs, [column])])
        s, d = band_edges(values[survivors], survivors)
        sources.append(s)
        targets.append(d)
        logger.info("band %d: %d edges", band, len(s))
    s, d = np.concatenate(sources), np.concatenate(targets)
    graph = coo_matrix((np.ones(len(s), dtype=np.int8), (s, d)), shape=(total, total)).tocsr()
    _, labels = connected_components(graph, directed=False)
    # Each component's first document (lowest index) survives; exact duplicates never enter the graph.
    first_in_component = np.full(labels.max() + 1, total, dtype=np.int64)
    np.minimum.at(first_in_component, labels[survivors], survivors)
    cluster = first_in_component[labels]
    # Status and WARC key as dictionary codes: string arrays of 150M rows would need tens of GB.
    status = np.where(
        ~exact_kept,
        STATUSES.index("exact_dup"),
        np.where(cluster == np.arange(total), STATUSES.index("kept"), STATUSES.index("fuzzy_dup")),
    )
    status = status.astype(np.int8)
    warc_codes = np.repeat(np.arange(len(warcs), dtype=np.int32), counts)
    table = pa.table(
        {
            "warc_key": pa.DictionaryArray.from_arrays(warc_codes, pa.array([warc_key(w) for w in warcs])),
            "id": pa.chunked_array([t["id"] for t in meta]),
            "status": pa.DictionaryArray.from_arrays(status, pa.array(STATUSES)),
            "cluster": np.where(exact_kept, cluster, -1),
        }
    )
    fs, path = filesystem_for(f"{ROOT}/dedup/{args.variant}/{args.name}.parquet")
    with fs.open(path, "wb") as f:
        pq.write_table(table, f, compression="zstd")
    summary = {"documents": total} | {s: int((status == i).sum()) for i, s in enumerate(STATUSES)}
    with fs.open(path.replace(".parquet", ".summary.json"), "w") as f:
        f.write(json.dumps(summary, indent=1))
    logger.info("%s", summary)


if __name__ == "__main__":
    main()
