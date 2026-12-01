# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Every released organic Nemotron-CC record of the release join, once per record ID, in shards.

These documents carry NVIDIA's quality labels, so classifier scores on them calibrate the ensemble
thresholds (``labels.py``). Every record is a Nemotron-CC document whatever WARC it came from, so URL-only
matches are kept. Output: ``{ROOT}/released/organic_all/part-NNNNN.jsonl.gz`` (``nemotron_id, quality,
dump, text``), ``SHARD_DOCS`` documents each.
"""

import gzip
import json
import logging
from concurrent.futures import ThreadPoolExecutor

from rigging.filesystem.buckets import filesystem_for

from experiments.nemotron_repro.extract import ROOT
from experiments.nemotron_repro.released import RELEASE_JOIN, read_jsonl

logger = logging.getLogger(__name__)

SHARD_DOCS = 100_000


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    fs, root = filesystem_for(RELEASE_JOIN)
    files = sorted(fs.glob(f"{root}/CC-MAIN-*.jsonl.gz"))
    logger.info("%d release-join files", len(files))
    seen: set[str] = set()
    buffer: list[dict] = []
    shard = 0

    def flush() -> None:
        nonlocal shard, buffer
        out_fs, out_path = filesystem_for(f"{ROOT}/released/organic_all/part-{shard:05d}.jsonl.gz")
        with out_fs.open(out_path, "wb") as f, gzip.open(f, "wt", encoding="utf-8") as g:
            for row in buffer:
                g.write(json.dumps(row, ensure_ascii=False) + "\n")
        shard += 1
        buffer = []

    # Executor.map submits everything at once, so read in batches to bound memory.
    batches = [files[i : i + 256] for i in range(0, len(files), 256)]
    with ThreadPoolExecutor(32) as pool:
        loaded = ((p, rows) for batch in batches for p, rows in zip(batch, pool.map(lambda p: read_jsonl(f"gs://{p}"), batch), strict=True))
        for path, rows in loaded:
            dump = path.rsplit("/", 1)[1][:15]
            for row in rows:
                if row["nemotron_kind2"] != "actual" or row["nemotron_id"] in seen:
                    continue
                seen.add(row["nemotron_id"])
                buffer.append(
                    {"nemotron_id": row["nemotron_id"], "quality": row["nemotron_quality"], "dump": dump, "text": row["text"]}
                )
                if len(buffer) == SHARD_DOCS:
                    flush()
    if buffer:
        flush()
    logger.info("%d organic documents in %d shards", len(seen), shard)


if __name__ == "__main__":
    main()
