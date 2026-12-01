# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stages 2-3 of the FineWeb 400M-1x reproduction: per-dump MinHash dedup, token counts and PII.

FineWeb deduplicated each dump on its own, over all of that dump's documents; here each dump is
deduplicated over the reproduction's WARCs of that dump (~0.15-0.5% of it), the analogue of the DCLM
reproduction's local BFF. Inputs are laid out as ``examples/fineweb.py`` would have read them: base
processing ran ``BASE_TASKS`` tasks over the dump's sorted WARC listing (task ``i % BASE_TASKS`` for the
``i``-th WARC, one output file per task) and MinHash ``MINHASH_TASKS`` tasks over those files (task
``b % MINHASH_TASKS`` for base file ``b``). Each WARC's index comes from the dump's ``warc.paths.gz``.
Document ids, and so which member of a duplicate cluster is kept, follow HF's task order among the
documents present. Each dump runs ``run_fineweb_dedup.py`` in the variant's pinned environment and
uploads ``{ROOT}/final/<variant>/<dump>/`` (deduplicated, the corpus) and
``{ROOT}/final_nodedup/<variant>/<dump>/`` (same pass without the dedup filter), ``_SUCCESS`` last::

    uv run iris --cluster marin job run --region us-central2 --cpu 32 --memory 64GB --disk 80GB \\
        --enable-extra-resources --no-wait --job-name fineweb-repro-dedup-0 -- \\
        python -m experiments.fineweb_repro.dedup --variant t164_pre133 --shard 0 --num-shards 8 \\
        --workers 4 --processes 5

A dump needs about 4x its compressed base output on local disk at peak (inputs, signatures, buckets,
per-task and merged outputs); the largest is 2.7 GB. Shards interleave the sorted dumps.
"""

import argparse
import gzip
import json
import logging
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from rigging.filesystem.buckets import filesystem_for

from experiments.baseline_collection.download_warcs import HTTP_TIMEOUT, RETRYABLE_STATUS_CODES
from experiments.fineweb_repro.base import (
    ROOT,
    SUCCESS,
    completed,
    dump_of,
    output_url,
    upload_dir,
    warc_key,
    warc_paths,
    write_marker,
)
from experiments.fineweb_repro.fineweb_runtime import NICE, VARIANTS, WORKDIR, FinewebRuntime, provision

logger = logging.getLogger(__name__)

RUNNER = Path(__file__).with_name("run_fineweb_dedup.py")
# examples/fineweb.py: base processing tasks per dump, and MinHash signature/filter tasks (TOTAL_TASKS).
BASE_TASKS = 8000
MINHASH_TASKS = 1000
CC_PREFIX = "s3://commoncrawl/"
LISTING_URL = "https://data.commoncrawl.org/crawl-data/{dump}/warc.paths.gz"
LISTING_ATTEMPTS = 10
EMPTY_GZIP = gzip.compress(b"")
LOG_FILES = ("stats.json", "executor.json")


def dump_listing(dump: str) -> list[str]:
    """The dump's WARCs (``s3://`` paths), sorted as datatrove lists them, from Common Crawl's ``warc.paths.gz``."""
    url = LISTING_URL.format(dump=dump)
    for attempt in range(LISTING_ATTEMPTS):
        response = requests.get(url, timeout=HTTP_TIMEOUT)
        if response.status_code not in RETRYABLE_STATUS_CODES:
            response.raise_for_status()
            return sorted(CC_PREFIX + line for line in gzip.decompress(response.content).decode().split())
        delay = min(300.0, 5.0 * 2**attempt)
        logger.warning("HTTP %d on %s (attempt %d); retrying in %.0fs", response.status_code, url, attempt + 1, delay)
        time.sleep(delay)
    raise RuntimeError(f"failed to fetch {url} after {LISTING_ATTEMPTS} attempts")


def minhash_task_inputs(warcs: list[str], listing: list[str]) -> dict[int, list[str]]:
    """MinHash task -> its WARCs in the order that task read them (base file order, then WARC order)."""
    index = {warc_path: i for i, warc_path in enumerate(listing)}
    missing = [w for w in warcs if w not in index]
    if missing:
        raise ValueError(f"{len(missing)} WARCs absent from the dump listing, e.g. {missing[:3]}")
    tasks: dict[int, list[tuple[int, int, str]]] = {}
    for warc_path in warcs:
        base_task = index[warc_path] % BASE_TASKS
        tasks.setdefault(base_task % MINHASH_TASKS, []).append((base_task, index[warc_path], warc_path))
    return {task: [w for _, _, w in sorted(entries)] for task, entries in tasks.items()}


def dedup_dump(
    runtime: FinewebRuntime, variant: str, dump: str, warcs: list[str], processes: int, scratch: Path
) -> dict:
    listing = dump_listing(dump)
    task_inputs = minhash_task_inputs(warcs, listing)
    work = Path(tempfile.mkdtemp(dir=scratch))
    try:
        inputs, downloads = work / "in", work / "download"
        inputs.mkdir()
        downloads.mkdir()
        for task in range(MINHASH_TASKS):
            with open(inputs / f"{task:05d}.jsonl.gz", "wb") as task_file:
                if task not in task_inputs:
                    task_file.write(EMPTY_GZIP)
                for warc_path in task_inputs.get(task, []):
                    fs, path = filesystem_for(f"{output_url(variant, warc_path)}/output/00000.jsonl.gz")
                    local = downloads / "warc.jsonl.gz"
                    fs.get(path, str(local))
                    with open(local, "rb") as f:
                        shutil.copyfileobj(f, task_file)  # concatenated gzip members read as one stream
                    local.unlink()
        command = [
            *NICE,
            str(runtime.python),
            str(RUNNER),
            "--input-dir",
            str(inputs),
            "--work-dir",
            str(work / "minhash"),
            "--output-dir",
            str(work / "out"),
            "--tasks",
            str(MINHASH_TASKS),
            "--workers",
            str(processes),
        ]
        with open(work / "runner.log", "w") as log:
            completed_run = subprocess.run(command, stdout=subprocess.PIPE, stderr=log, text=True, env=runtime.env)
        if completed_run.returncode != 0:
            fs, path = filesystem_for(f"{ROOT}/failures/dedup/{variant}/{dump}.log")
            fs.put(str(work / "runner.log"), path)
            raise RuntimeError(f"dedup failed for {variant}/{dump} (exit {completed_run.returncode})")
        result_line = next(line for line in completed_run.stdout.splitlines() if line.startswith("RESULT "))
        result = json.loads(result_line[len("RESULT ") :])
        payload = {
            "variant": variant,
            "dump": dump,
            "base_tasks": BASE_TASKS,
            "minhash_tasks": MINHASH_TASKS,
            "listing_size": len(listing),
            "minhash_task_inputs": {str(t): ws for t, ws in sorted(task_inputs.items())},
            **result,
            "runtime": runtime.provenance,
        }
        for name, url in (
            ("deduped", f"{ROOT}/final/{variant}/{dump}"),
            ("nodedup", f"{ROOT}/final_nodedup/{variant}/{dump}"),
        ):
            upload_dir(work / "out" / name, url)
            write_marker(url, payload)
        logs = work / "logs_upload"
        for file in (work / "minhash" / "logs").rglob("*"):
            if file.name in LOG_FILES and file.parent.parent == work / "minhash" / "logs":
                (logs / file.parent.name).mkdir(parents=True, exist_ok=True)
                shutil.copy(file, logs / file.parent.name / file.name)
        shutil.copy(work / "runner.log", logs / "runner.log")
        upload_dir(logs, f"{ROOT}/minhash/{variant}/{dump}/logs")
        return payload
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    parser.add_argument("--dumps", nargs="+", help="Only these dumps (default: all).")
    parser.add_argument("--shard", type=int, default=0, help="Interleaved shard of the sorted dumps.")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--workers", type=int, required=True, help="Dumps in flight.")
    parser.add_argument("--processes", type=int, required=True, help="datatrove worker processes per dump.")
    parser.add_argument("--workdir", type=Path, default=WORKDIR)
    args = parser.parse_args()

    by_dump: dict[str, list[str]] = {}
    for warc_path in warc_paths():
        by_dump.setdefault(dump_of(warc_path), []).append(warc_path)
    if args.dumps:
        unknown = set(args.dumps) - set(by_dump)
        if unknown:
            raise ValueError(f"unknown dumps: {sorted(unknown)}")
        by_dump = {d: by_dump[d] for d in args.dumps}
    by_dump = {d: by_dump[d] for d in sorted(by_dump)[args.shard :: args.num_shards]}
    done = completed(args.variant)
    missing = [w for ws in by_dump.values() for w in ws if warc_key(w) not in done]
    if missing:
        raise RuntimeError(f"{len(missing)} WARCs lack base output for {args.variant}, e.g. {missing[:3]}")
    final_fs, final_path = filesystem_for(f"{ROOT}/final/{args.variant}")
    finished = {p.split("/")[-2] for p in final_fs.glob(f"{final_path}/*/{SUCCESS}")}
    todo = sorted(d for d in by_dump if d not in finished)
    logger.info("%d dumps, %d to deduplicate", len(by_dump), len(todo))

    runtime = provision(args.workdir, VARIANTS[args.variant].snapshot)
    scratch = args.workdir / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    failures = []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {
            pool.submit(dedup_dump, runtime, args.variant, d, by_dump[d], args.processes, scratch): d for d in todo
        }
        for future in as_completed(futures):
            dump = futures[future]
            if future.exception() is not None:
                failures.append(dump)
                logger.error("Failed %s: %s", dump, future.exception())
                continue
            r = future.result()
            logger.info("%s: %d -> %d docs after dedup in %.0fs", dump, r["docs_in"], r["docs_kept"], r["secs"])
    if failures:
        raise RuntimeError(f"{len(failures)} dumps failed; rerun to retry them: {failures}")


if __name__ == "__main__":
    main()
