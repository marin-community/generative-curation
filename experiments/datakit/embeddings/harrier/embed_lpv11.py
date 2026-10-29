# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Embed the decontaminated lpv11 8M pool with Harrier on TPU workers, one output file per input shard.

Inputs are the ``data-*.jsonl.gz`` shards of the decontaminated pool (``doc_id``, ``text``). Each output
``{out}/{shard}.parquet`` holds ``record_id`` and the int8-quantized 1,024-dim embedding, in input
order, with the same quantization as the Datakit Harrier attributes. Texts are cut to
``HARRIER_MAX_RAW_TEXT_CHARS`` characters and then to their first ``HARRIER_MAX_TOKENS`` tokens. Shards
with an existing output are skipped, so the job is resumable.

    python -m experiments.datakit.embeddings.harrier.embed_lpv11 --out <prefix> --tpu v4-8 --limit-files 2
"""

import argparse
import concurrent.futures
import gzip
import json
import logging
import os
import time
from collections import deque
from collections.abc import Iterator

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from fray.types import ResourceConfig
from marin.processing.embeddings.harrier import HARRIER_DIM, HARRIER_MAX_TOKENS, HARRIER_REPO, HARRIER_REVISION
from marin.processing.embeddings.harrier_jax import HarrierJaxConfig, load_harrier_jax
from rigging.filesystem.storage_path import StoragePath
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset, ShardInfo

from experiments.datakit.embeddings.harrier.pipeline import (
    HARRIER_MAX_RAW_TEXT_CHARS,
    QUANT_RANGE,
    QUANT_SCALE,
    quantize_to_int8,
)

logger = logging.getLogger(__name__)

SOURCE = (
    "gs://marin-us-central2/documents/baseline_lpv11_fastpipe_v2_1_fused_deduped/8582115warcs/"
    "deduped_c075_decon-full-val-pooldf1000-codedf100"
)
EMBED_CHUNK_DOCS = 4_096
# Chunks tokenized ahead of the device; the fast tokenizer releases the GIL, so this overlaps the TPU.
TOKENIZE_AHEAD = 2
WORKER_CPUS = 32
SCHEMA = pa.schema([("record_id", pa.string()), ("embedding", pa.list_(pa.int8(), HARRIER_DIM))])


def _config() -> HarrierJaxConfig:
    return HarrierJaxConfig(
        model=HARRIER_REPO,
        revision=HARRIER_REVISION,
        tokenizer_revision=HARRIER_REVISION,
        dimensions=HARRIER_DIM,
        max_tokens=HARRIER_MAX_TOKENS,
        compute_dtype="bfloat16",
        platform="tpu",
    )


def _read_shard(path: str) -> tuple[list[str], list[str]]:
    ids, texts = [], []
    with StoragePath(path).open("rb") as raw, gzip.open(raw, "rt", encoding="utf-8") as fh:
        for line in fh:
            record = json.loads(line)
            ids.append(record["doc_id"])
            texts.append(record["text"][:HARRIER_MAX_RAW_TEXT_CHARS])
    return ids, texts


def _output_path(out: str, source: str) -> str:
    return f"{out}/{os.path.basename(source).removesuffix('.jsonl.gz')}.parquet"


def _embed_files(out: str):
    def run(paths: Iterator[str], shard: ShardInfo) -> Iterator[dict]:
        # Zephyr runs this in a forked subprocess, where the tokenizers library turns its thread pool off.
        os.environ["TOKENIZERS_PARALLELISM"] = "true"
        embedder = load_harrier_jax(_config())
        paths = list(paths)
        with concurrent.futures.ThreadPoolExecutor(TOKENIZE_AHEAD + 1) as pool:
            next_read = pool.submit(_read_shard, paths[0]) if paths else None
            for n, path in enumerate(paths):
                start = time.time()
                ids, texts = next_read.result()
                next_read = pool.submit(_read_shard, paths[n + 1]) if n + 1 < len(paths) else None
                starts = list(range(0, len(texts), EMBED_CHUNK_DOCS))
                pending = deque(
                    pool.submit(embedder.tokenize, texts[i : i + EMBED_CHUNK_DOCS], truncate=True)
                    for i in starts[:TOKENIZE_AHEAD]
                )
                chunks = []
                for k in range(len(starts)):
                    token_ids = pending.popleft().result()
                    if k + TOKENIZE_AHEAD < len(starts):
                        i = starts[k + TOKENIZE_AHEAD]
                        pending.append(pool.submit(embedder.tokenize, texts[i : i + EMBED_CHUNK_DOCS], truncate=True))
                    chunks.append(quantize_to_int8(embedder.embed_token_ids(token_ids)))
                vectors = np.concatenate(chunks) if chunks else np.empty((0, HARRIER_DIM), np.int8)
                table = pa.table(
                    {
                        "record_id": pa.array(ids, pa.string()),
                        "embedding": pa.FixedSizeListArray.from_arrays(pa.array(vectors.reshape(-1)), HARRIER_DIM),
                    },
                    schema=SCHEMA,
                )
                with StoragePath(_output_path(out, path)).open("wb") as fh:
                    pq.write_table(table, fh, compression="zstd")
                seconds = time.time() - start
                logger.info("embedded %s: %d docs in %.0fs (%.1f docs/s)", path, len(ids), seconds, len(ids) / seconds)
                yield {"file": os.path.basename(path), "docs": len(ids), "seconds": seconds}

    return run


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=SOURCE)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tpu", required=True, help="TPU variant per worker, e.g. v4-8.")
    ap.add_argument("--max-workers", type=int, default=1)
    ap.add_argument("--limit-files", type=int, help="Embed only the first N source shards (pilots).")
    ap.add_argument("--files", nargs="+", help="Embed only these source shard names (pilots).")
    a = ap.parse_args()
    files = sorted(str(m) for m in StoragePath(f"{a.source}/data-*.jsonl.gz").glob())[: a.limit_files]
    if a.files:
        files = [f for f in files if os.path.basename(f) in set(a.files)]
    done = {str(m) for m in StoragePath(f"{a.out}/*.parquet").glob()}
    todo = [f for f in files if _output_path(a.out, f) not in done]
    logger.info("%d of %d shards left; int8 scale %.6f (range %.2f)", len(todo), len(files), QUANT_SCALE, QUANT_RANGE)
    if not todo:
        return
    ctx = ZephyrContext(
        name="harrier-embed-lpv11",
        resources=ResourceConfig.with_tpu(a.tpu, cpu=WORKER_CPUS, ram="64g", disk="64g"),
        coordinator_resources=ResourceConfig(cpu=2, ram="32g", preemptible=False),
        max_workers=a.max_workers,
    )
    ctx.execute(Dataset.from_list(todo).map_shard(_embed_files(a.out)), verbose=True)


if __name__ == "__main__":
    main()
