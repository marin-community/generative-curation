# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 2 of the DCLM-Baseline 400M-1x reproduction: BFF dedup over the whole pool with one bloom filter.

Runs DCLM's ``bff`` binary (built from the pinned DCLM commit) with the DCLM paper's parameters: 13-gram
paragraph and document removal (``--remove-type old-both``) at threshold 0.8 and a 1% n-gram
false-positive rate. Dedup scope is the full 400M-1x pool, as a DCLM competitor applying the baseline
recipe at this scale would run it.

The post-heuristics pool (~140 GB gzip) does not fit on a worker's 100 GB disk, so files are staged in
batches on disk (/cache) that share one bloom filter (~75 GB) through ``--bloom-filter-file``, kept in
/tmp (tmpfs). ``bff`` itself shuffles its inputs with an unseeded RNG, so a sequence of batches is
another valid processing order, not an approximation. Batch membership and order are fixed by
``BATCH_SEED``, so a restarted attempt rewrites every output; ``_SUCCESS`` is written last.

``bff`` builds each output file in memory, so keep ``--threads`` well under the host's 240 vCPUs::

    uv run iris --cluster marin job run --tpu v4-8 --preemptible --region us-central2 \\
        --enable-extra-resources --cpu 200 --memory 360GB --disk 90GB --max-retries 10 \\
        --no-wait --job-name dclm-repro-bff -- python -m experiments.dclm_repro.bff --threads 120
"""

import argparse
import json
import logging
import random
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from marin.transform.bff_dedup import _build_bff, _ensure_cmake
from rigging.filesystem.buckets import filesystem_for

from experiments.dclm_repro.dclm_runtime import provision
from experiments.dclm_repro.heuristics import HEURISTICS
from experiments.dclm_repro.stage import ROOT

logger = logging.getLogger(__name__)

BFF_ROOT = f"{ROOT}/bff"
INPUT_ROOT = f"{HEURISTICS.root}/processed_data"
BATCH_SEED = 0
BATCH_BYTES = 15 * 1024**3
# Tokens per gzip byte of stage-1 output, measured on a stage-1 file (12.0M tokens in 27.0 MB). bff only
# counts 13-grams inside paragraphs of at least 13 tokens, so total tokens over-estimates the n-gram
# count, which is the direction bff's documentation recommends.
TOKENS_PER_GZIP_BYTE = 0.445
BFF_ARGS = [
    "--fp-rate",
    "0.01",
    "--min-ngram-size",
    "13",
    "--max-ngram-size",
    "13",
    "--filtering-threshold",
    "0.8",
    "--remove-type",
    "old-both",
]
TRANSFER_THREADS = 64


def list_inputs() -> dict[str, int]:
    """Stage-1 output files (relative to INPUT_ROOT) and their sizes."""
    fs, root = filesystem_for(INPUT_ROOT)
    sizes = {}
    for path, info in fs.find(root, detail=True).items():
        sizes[path[len(root) + 1 :]] = info["size"]
    return sizes


def make_batches(sizes: dict[str, int]) -> list[list[str]]:
    relpaths = sorted(sizes)
    random.Random(BATCH_SEED).shuffle(relpaths)
    batches: list[list[str]] = [[]]
    batch_bytes = 0
    for relpath in relpaths:
        if batch_bytes >= BATCH_BYTES:
            batches.append([])
            batch_bytes = 0
        batches[-1].append(relpath)
        batch_bytes += sizes[relpath]
    return batches


def _transfer(pairs: list[tuple[str, str]], download: bool) -> None:
    def one(pair: tuple[str, str]) -> None:
        local, url = pair
        fs, path = filesystem_for(url)
        if download:
            Path(local).parent.mkdir(parents=True, exist_ok=True)
            fs.get(path, local)
        else:
            fs.put(local, path)

    with ThreadPoolExecutor(TRANSFER_THREADS) as pool:
        list(pool.map(one, pairs))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--workdir", type=Path, default=Path("/tmp/dclm_repro_bff"))
    parser.add_argument("--staging", type=Path, default=Path("/cache/dclm_repro_bff"), help="On disk, not tmpfs.")
    args = parser.parse_args()

    sizes = list_inputs()
    expected_ngrams = int(sum(sizes.values()) * TOKENS_PER_GZIP_BYTE)
    batches = make_batches(sizes)
    logger.info("%d files, %.1f GB, %d batches, expected n-grams %.3g", len(sizes), sum(sizes.values()) / 1e9, len(batches), expected_ngrams)

    runtime = provision(args.workdir, ())
    _ensure_cmake()
    bff = _build_bff(str(runtime.repo), "", "")
    filter_path = args.workdir / "bloom_filter.bin"
    filter_path.unlink(missing_ok=True)

    log_lines = []
    for index, batch in enumerate(batches):
        start = time.time()
        shutil.rmtree(args.staging, ignore_errors=True)
        in_dir, out_dir = args.staging / "in", args.staging / "out"
        _transfer([(str(in_dir / r), f"{INPUT_ROOT}/{r}") for r in batch], download=True)
        # bff creates only the top output directory, not the nested crawl=/segment/ directories.
        for r in batch:
            (out_dir / r).parent.mkdir(parents=True, exist_ok=True)
        command = [
            bff,
            "bff",
            "--inputs",
            str(in_dir),
            "--output-directory",
            str(out_dir),
            "--bloom-filter-file",
            str(filter_path),
            "--expected-ngram-count",
            str(expected_ngrams),
            "--threads",
            str(args.threads),
            "--no-progress-bar",
            *BFF_ARGS,
        ]
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
        summary = [line for line in completed.stdout.splitlines() if not line.startswith("Processing ")]
        # bff writes no output for a file whose documents were all removed.
        written = [r for r in batch if (out_dir / r).exists()]
        log_lines.append({"batch": index, "files": len(batch), "files_written": len(written), "stdout": summary})
        _transfer([(str(out_dir / r), f"{BFF_ROOT}/processed_data/{r}") for r in written], download=False)
        logger.info(
            "Batch %d/%d (%d files, %d written) in %.0fs: %s",
            index + 1,
            len(batches),
            len(batch),
            len(written),
            time.time() - start,
            summary[-6:],
        )

    fs, path = filesystem_for(f"{BFF_ROOT}/_SUCCESS")
    with fs.open(path, "w") as f:
        json.dump({"expected_ngrams": expected_ngrams, "batches": log_lines}, f, indent=2)


if __name__ == "__main__":
    main()
