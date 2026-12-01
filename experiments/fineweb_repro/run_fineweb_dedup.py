# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run FineWeb's per-dump MinHash deduplication, token counting and PII formatting with datatrove.

Executes inside the pinned environment built by ``fineweb_runtime``. Stages 1-4 are the four
``SlurmPipelineExecutor``s of datatrove's ``examples/fineweb.py`` (v0.2.0) after base processing,
block for block and with the same ``MinhashConfig``, run by ``LocalPipelineExecutor``. Signatures and
the final filter run the example's ``--tasks`` (1000) tasks; ``--input-dir`` holds exactly that many
``NNNNN.jsonl.gz`` files, file ``r`` being the documents HF's task ``r`` read (see ``dedup.py``), so
document ids ``(task, index)`` order documents as HF's did. Buckets run one task per bucket instead of
50 (each bucket task covers a hash range; the duplicate pairs found are the same). Also writes the
no-dedup variant: the same final pass without ``MinhashDedupFilter``. Each variant's per-task outputs
are merged in task order into one ``00000.jsonl.gz``. Prints one ``RESULT {json}`` line.
"""

import argparse
import gzip
import json
import os
import shutil
import time

from datatrove.executor.local import LocalPipelineExecutor
from datatrove.pipeline.dedup import MinhashDedupCluster, MinhashDedupFilter, MinhashDedupSignature
from datatrove.pipeline.dedup.minhash import MinhashConfig, MinhashDedupBuckets
from datatrove.pipeline.formatters import PIIFormatter
from datatrove.pipeline.readers import JsonlReader
from datatrove.pipeline.tokens import TokensCounter
from datatrove.pipeline.writers.jsonl import JsonlWriter


def _merge_tasks(folder: str, tasks: int, output: str) -> int:
    """Concatenate ``folder``'s per-task ``NNNNN.jsonl.gz`` in task order into ``output``; returns the line count."""
    os.makedirs(os.path.dirname(output), exist_ok=True)
    lines = 0
    with gzip.open(output, "wb", compresslevel=6) as out:
        for rank in range(tasks):
            path = os.path.join(folder, f"{rank:05d}.jsonl.gz")
            if not os.path.exists(path):
                continue
            with gzip.open(path, "rb") as f:
                for line in f:
                    out.write(line)
                    lines += 1
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--work-dir", required=True, help="Signatures, buckets, remove_ids, logs.")
    parser.add_argument("--output-dir", required=True, help="Writes deduped/00000.jsonl.gz and nodedup/00000.jsonl.gz.")
    parser.add_argument("--tasks", type=int, required=True, help="Signature and filter tasks (the example's 1000).")
    parser.add_argument("--workers", type=int, required=True, help="Processes.")
    args = parser.parse_args()
    work, out, tasks, workers = args.work_dir, args.output_dir, args.tasks, args.workers
    inputs = sorted(os.listdir(args.input_dir))
    if inputs != [f"{rank:05d}.jsonl.gz" for rank in range(tasks)]:
        raise ValueError(f"--input-dir must hold exactly {tasks} files 00000.jsonl.gz.., found {len(inputs)}")
    start = time.time()

    minhash_config = MinhashConfig(use_64bit_hashes=True, num_buckets=14, hashes_per_bucket=8, n_grams=5)
    input_reader = JsonlReader(args.input_dir)

    stage1 = LocalPipelineExecutor(
        pipeline=[input_reader, MinhashDedupSignature(output_folder=f"{work}/signatures", config=minhash_config)],
        tasks=tasks,
        workers=workers,
        logging_dir=f"{work}/logs/signatures",
    )
    stage2 = LocalPipelineExecutor(
        pipeline=[
            MinhashDedupBuckets(
                input_folder=f"{work}/signatures",
                output_folder=f"{work}/buckets",
                config=MinhashConfig(use_64bit_hashes=True),
            )
        ],
        tasks=minhash_config.num_buckets,
        workers=min(workers, minhash_config.num_buckets),
        logging_dir=f"{work}/logs/buckets",
        depends=stage1,
    )
    stage3 = LocalPipelineExecutor(
        pipeline=[
            MinhashDedupCluster(
                input_folder=f"{work}/buckets", output_folder=f"{work}/remove_ids", config=minhash_config
            )
        ],
        tasks=1,
        workers=1,
        logging_dir=f"{work}/logs/clustering",
        depends=stage2,
    )
    stage4 = LocalPipelineExecutor(
        pipeline=[
            input_reader,
            TokensCounter(),
            MinhashDedupFilter(input_folder=f"{work}/remove_ids"),
            PIIFormatter(),
            JsonlWriter(f"{work}/tasks/deduped"),
        ],
        tasks=tasks,
        workers=workers,
        logging_dir=f"{work}/logs/filtering",
        depends=stage3,
    )
    stage4.run()
    LocalPipelineExecutor(
        pipeline=[input_reader, TokensCounter(), PIIFormatter(), JsonlWriter(f"{work}/tasks/nodedup")],
        tasks=tasks,
        workers=workers,
        logging_dir=f"{work}/logs/nodedup",
    ).run()
    result = {}
    for name, key in (("nodedup", "docs_in"), ("deduped", "docs_kept")):
        result[key] = _merge_tasks(f"{work}/tasks/{name}", tasks, f"{out}/{name}/00000.jsonl.gz")
        shutil.rmtree(f"{work}/tasks/{name}")
    result["secs"] = time.time() - start
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
