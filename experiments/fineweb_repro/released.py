# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Collect the released FineWeb and FineWeb-Edu documents of the reproduction's WARCs, for parity checks.

- ``fineweb_cc``: the FineWeb v1.4.0 rows ``filter_fineweb_cc`` joined to the 10,364 WARCs (in-region,
  one file per HF shard, named by dump), restricted to the selected WARCs.
- ``fineweb_edu``: ``fineweb_edu_10k``'s rows (``fineweb_score``/``fineweb_int_score``) for those WARCs.
- ``sidecar``: ``(id, file_path, language_score, date)`` re-read from HF for a few dumps, since
  ``fineweb_cc`` dropped those two columns. Only those column chunks are fetched (HTTP range reads of
  each shard), at the commit the ``v1.4.0`` branch points to.

Covers the pilot WARCs (``base.pilot_selection``). Writes ``{ROOT}/released/fineweb_cc_pilot/<dump>.jsonl.gz``,
``fineweb_edu_pilot.jsonl.gz`` and ``sidecar_pilot.parquet``::

    uv run iris --cluster marin job run --region us-central2 --cpu 8 --memory 16GB \\
        --enable-extra-resources --no-wait --job-name fineweb-repro-released -e HF_TOKEN "$HF_TOKEN" -- \\
        python -m experiments.fineweb_repro.released --sidecar-dumps CC-MAIN-2013-20 CC-MAIN-2022-40
"""

import argparse
import gzip
import json
import logging
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem
from rigging.filesystem.buckets import filesystem_for

from experiments.baseline_collection.filter_fineweb_cc import _hf_retry
from experiments.fineweb_repro.base import ROOT, dump_of, pilot_selection, warc_paths

logger = logging.getLogger(__name__)

FINEWEB_CC_DOCS = "gs://marin-us-central2/documents/baseline_fineweb_cc/10364warcs"
FINEWEB_EDU_DOCS = "gs://marin-us-central2/filtered/dclm_400m_1x_10k_fineweb_edu-0d49e9"
HF_REPO = "HuggingFaceFW/fineweb"
HF_RELEASE_BRANCH = "v1.4.0"
SIDECAR_COLUMNS = ["id", "file_path", "language_score", "date"]
READ_THREADS = 16


def _rows_for(url: str, warcs: frozenset[str]) -> list[dict]:
    fs, path = filesystem_for(url)
    with fs.open(path, "rb") as raw, gzip.open(raw, "rt") as f:
        return [row for line in f if (row := json.loads(line))["file_path"] in warcs]


def collect_jsonl(source: str, glob: str, warcs: frozenset[str], destination: str) -> int:
    fs, path = filesystem_for(source)
    files = sorted(fs.glob(f"{path}/{glob}"))
    logger.info("scanning %d files under %s", len(files), source)
    with ThreadPoolExecutor(READ_THREADS) as pool:
        chunks = list(pool.map(lambda p: _rows_for(f"gs://{p}", warcs), files))
    out_fs, out_path = filesystem_for(destination)
    count = 0
    with out_fs.open(out_path, "wb") as raw, gzip.open(raw, "wt") as f:
        for chunk in chunks:
            for row in chunk:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
    logger.info("wrote %d rows to %s", count, destination)
    return count


def _sidecar_shard(shard: str, warc_array: pa.Array) -> pa.Table:
    def read() -> pa.Table:
        # A fresh, uncached client per read: a shared HfFileSystem's HTTP client gets closed under other threads.
        hf = HfFileSystem(skip_instance_cache=True)
        with hf.open(shard, "rb", block_size=1 << 22) as f:
            table = pq.ParquetFile(f).read(columns=SIDECAR_COLUMNS)
        return table.filter(pc.is_in(table.column("file_path"), value_set=warc_array))

    return _hf_retry(read)


def collect_sidecar(dumps: list[str], warcs: frozenset[str], destination: str) -> int:
    commit = next(
        b.target_commit
        for b in HfApi().list_repo_refs(HF_REPO, repo_type="dataset").branches
        if b.name == HF_RELEASE_BRANCH
    )
    logger.info("%s branch %s is commit %s", HF_REPO, HF_RELEASE_BRANCH, commit)
    hf = HfFileSystem()
    warc_array = pa.array(sorted(w for w in warcs if dump_of(w) in dumps), type=pa.string())
    shards = []
    for dump in dumps:
        listing = _hf_retry(hf.ls, f"datasets/{HF_REPO}@{commit}/data/{dump}", detail=False)
        shards += sorted(p for p in listing if p.endswith(".parquet"))
    logger.info("reading %s from %d shards of %s", SIDECAR_COLUMNS, len(shards), dumps)
    with ThreadPoolExecutor(READ_THREADS) as pool:
        tables = list(pool.map(lambda s: _sidecar_shard(s, warc_array), shards))
    table = pa.concat_tables(tables)
    out_fs, out_path = filesystem_for(destination)
    with out_fs.open(out_path, "wb") as f:
        pq.write_table(table.replace_schema_metadata({"hf_commit": commit}), f)
    logger.info("wrote %d sidecar rows to %s", table.num_rows, destination)
    return table.num_rows


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sidecar-dumps", nargs="*", default=[])
    args = parser.parse_args()

    warcs = frozenset(pilot_selection(warc_paths()))
    dumps = sorted({dump_of(w) for w in warcs})
    name = "pilot"
    total_cc = sum(
        collect_jsonl(
            FINEWEB_CC_DOCS, f"data-{dump}-*.jsonl.gz", warcs, f"{ROOT}/released/fineweb_cc_{name}/{dump}.jsonl.gz"
        )
        for dump in dumps
    )
    total_edu = collect_jsonl(FINEWEB_EDU_DOCS, "data-*.jsonl.gz", warcs, f"{ROOT}/released/fineweb_edu_{name}.jsonl.gz")
    missing = sorted(set(args.sidecar_dumps) - set(dumps))
    if missing:
        raise ValueError(f"sidecar dumps {missing} are not among the selection's dumps {dumps}")
    total_sidecar = (
        collect_sidecar(args.sidecar_dumps, warcs, f"{ROOT}/released/sidecar_{name}.parquet")
        if args.sidecar_dumps
        else 0
    )
    logger.info("released docs: fineweb_cc %d, fineweb_edu %d, sidecar %d", total_cc, total_edu, total_sidecar)


if __name__ == "__main__":
    main()
