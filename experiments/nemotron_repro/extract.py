# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 1 of the Nemotron-CC 400M-1x reproduction: extraction and English selection, per WARC.

Input is the 10,364 Common Crawl WARCs of DCLM's 400M-1x pool, the same WARCs ``nemotron_full_10k``
holds the released Nemotron-CC documents of. Each WARC is streamed from Common Crawl into a named pipe
that the runner reads, in ranged requests of ``STREAM_CHUNK`` bytes, so nothing lands on the host's
disk (Iris workers have ~90 GB shared by every task on the host, and a WARC is ~1 GB for ~25 minutes of
extraction). A WARC counts only if every byte reached the runner. Each requested
``nemotron_runtime.VARIANTS`` environment gets its own stream; its output (``docs.jsonl.gz``,
``records.jsonl.gz``, runner log) goes to ``{ROOT}/extract/<variant>/<warc key>/`` with ``_SUCCESS`` last,
so reruns skip finished work.

CPU jobs in us-central2 land on v4 hosts' spare CPUs; the runner runs under ``nice -n 19``, so keep the
busy workers to about 2/3 of ``--cpu``::

    uv run iris --cluster marin job run --region us-central2 --cpu 24 --memory 48GB --disk 40GB \\
        --max-retries 20 --no-wait --job-name nemotron-repro-pilot-extract-0 -- \\
        python -m experiments.nemotron_repro.extract --pilot --shard 0 --num-shards 2 --workers 16
"""

import argparse
import errno
import logging
import os
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from rigging.filesystem.buckets import filesystem_for

from experiments.baseline_collection.download_warcs import HTTP_TIMEOUT, RETRYABLE_STATUS_CODES, _s3_to_https
from experiments.fineweb_repro.base import (
    START_STAGGER,
    SUCCESS,
    pilot_selection,
    upload_dir,
    warc_key,
    warc_paths,
    write_marker,
)
from experiments.nemotron_repro.nemotron_runtime import VARIANTS, WORKDIR, NemotronRuntime, provision

logger = logging.getLogger(__name__)

ROOT = "gs://marin-us-central2/tmp/ttl=30d/nemotron_repro"
STREAM_CHUNK = 64 << 20
FETCH_ATTEMPTS = 10
FETCH_BACKOFF_CAP = 300.0
PIPE_OPEN_TIMEOUT = 600.0
WARC_ATTEMPTS = 3


def _fetch(url: str, headers: dict[str, str], method: str = "GET") -> requests.Response:
    """One request with retries on 429/503 and connection errors."""
    for attempt in range(FETCH_ATTEMPTS):
        delay = min(FETCH_BACKOFF_CAP, 5.0 * 2**attempt)
        try:
            response = requests.request(method, url, headers=headers, timeout=HTTP_TIMEOUT)
            if response.status_code in RETRYABLE_STATUS_CODES:
                logger.warning("HTTP %d on %s (attempt %d); retrying in %.0fs", response.status_code, url, attempt + 1, delay)
                time.sleep(delay)
                continue
            response.raise_for_status()
            return response
        except requests.exceptions.RequestException as e:
            logger.warning("%s %s failed (attempt %d): %s; retrying in %.0fs", method, url, attempt + 1, e, delay)
            time.sleep(delay)
    raise RuntimeError(f"{method} {url} failed after {FETCH_ATTEMPTS} attempts")


def stream_warc(warc_path: str, pipe: Path, status: dict) -> None:
    """Write the WARC into the named pipe ``pipe`` in ranged requests; ``status["complete"]`` on success."""
    url = _s3_to_https(warc_path)
    size = int(_fetch(url, {}, method="HEAD").headers["Content-Length"])
    deadline = time.monotonic() + PIPE_OPEN_TIMEOUT
    while True:  # Wait for the runner to open the pipe without blocking forever if it never does.
        try:
            fd = os.open(pipe, os.O_WRONLY | os.O_NONBLOCK)
            break
        except OSError as e:
            if e.errno != errno.ENXIO or time.monotonic() > deadline:
                raise
            time.sleep(0.2)
    os.set_blocking(fd, True)
    offset = 0
    try:
        with os.fdopen(fd, "wb") as out:
            while offset < size:
                end = min(offset + STREAM_CHUNK, size) - 1
                data = _fetch(url, {"Range": f"bytes={offset}-{end}"}).content
                if len(data) != end - offset + 1:
                    raise RuntimeError(f"short range read of {warc_path} at {offset}: {len(data)} bytes")
                out.write(data)
                offset += len(data)
        status["complete"] = offset == size
    except BrokenPipeError:
        status["error"] = f"runner closed the pipe at {offset}/{size} bytes"


def output_url(variant: str, warc_path: str) -> str:
    return f"{ROOT}/extract/{variant}/{warc_key(warc_path)}"


def completed(variant: str) -> set[str]:
    fs, path = filesystem_for(f"{ROOT}/extract/{variant}")
    return {p[len(path) + 1 :].removesuffix(f"/{SUCCESS}") for p in fs.glob(f"{path}/*/*/*/{SUCCESS}")}


def _extract_streamed(runtime: NemotronRuntime, warc_path: str, out: Path, log_path: Path, brotli_shim: bool) -> dict:
    pipe = out / "warc.pipe"
    os.mkfifo(pipe)
    status: dict = {}
    writer = threading.Thread(target=lambda: _record_failure(status, stream_warc, warc_path, pipe, status))
    writer.start()
    try:
        result = runtime.run_warc(pipe, warc_path, out / "data", log_path, brotli_shim)
    finally:
        writer.join()
    if not status.get("complete"):
        raise RuntimeError(f"stream of {warc_path} incomplete: {status.get('error', 'unknown')}")
    return result


def _record_failure(status: dict, fn, *args) -> None:
    try:
        fn(*args)
    except Exception as e:  # reported through status; the caller raises
        status["error"] = f"{type(e).__name__}: {e}"


def _run_variant(runtime: NemotronRuntime, warc_path: str, work: Path, brotli_shim: bool) -> dict:
    out = Path(tempfile.mkdtemp(dir=work))
    log_path = out / "runner.log"
    for attempt in range(WARC_ATTEMPTS):
        try:
            result = _extract_streamed(runtime, warc_path, out, log_path, brotli_shim)
            break
        except RuntimeError as e:
            logger.warning("%s attempt %d failed: %s", warc_key(warc_path), attempt + 1, e)
            shutil.rmtree(out / "data", ignore_errors=True)
            (out / "warc.pipe").unlink(missing_ok=True)
            if attempt == WARC_ATTEMPTS - 1:
                fs, path = filesystem_for(f"{ROOT}/failures/{runtime.variant.name}/{warc_key(warc_path)}.log")
                fs.put(str(log_path), path)
                raise
    shutil.move(str(log_path), out / "data" / "runner.log")
    url = output_url(runtime.variant.name, warc_path)
    upload_dir(out / "data", url)
    payload = {
        "warc": warc_path,
        "variant": runtime.variant.name,
        "brotli_shim": brotli_shim,
        **result,
        "runtime": runtime.provenance,
    }
    write_marker(url, payload)
    return payload


def process_warc(
    warc_path: str, runtimes: list[NemotronRuntime], scratch: Path, delay: float, brotli_shim: bool
) -> list[dict]:
    time.sleep(delay)
    work = Path(tempfile.mkdtemp(dir=scratch))
    try:
        with ThreadPoolExecutor(len(runtimes)) as pool:
            futures = [pool.submit(_run_variant, r, warc_path, work, brotli_shim) for r in runtimes]
            return [f.result() for f in futures]
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pilot", action="store_true", help="Only the FineWeb repro's 40 pilot WARCs.")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--variants", nargs="+", default=["s2408"], choices=sorted(VARIANTS))
    parser.add_argument("--workers", type=int, required=True, help="WARCs in flight; each runs every variant.")
    parser.add_argument("--workdir", type=Path, default=WORKDIR)
    parser.add_argument("--brotli-shim", action="store_true", help="see run_extract_warc --brotli-shim")
    args = parser.parse_args()

    paths = warc_paths()
    selected = (pilot_selection(paths) if args.pilot else paths)[args.shard :: args.num_shards]
    if args.limit is not None:
        selected = selected[: args.limit]
    runtimes = {name: provision(args.workdir, VARIANTS[name]) for name in args.variants}
    done = {name: completed(name) for name in args.variants}
    todo = []
    for warc_path in selected:
        pending = [runtimes[n] for n in args.variants if warc_key(warc_path) not in done[n]]
        if pending:
            todo.append((warc_path, pending))
    logger.info("%d WARCs selected, %d with unfinished variants", len(selected), len(todo))

    scratch = args.workdir / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    failures = []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {
            pool.submit(process_warc, w, rs, scratch, START_STAGGER * i if i < args.workers else 0.0, args.brotli_shim): w
            for i, (w, rs) in enumerate(todo)
        }
        for finished, future in enumerate(as_completed(futures), start=1):
            warc_path = futures[future]
            if future.exception() is not None:
                failures.append(warc_path)
                logger.error("Failed %s: %s", warc_path, future.exception())
                continue
            summary = ", ".join(
                f"{p['variant']} {p['counts'].get('english', 0)}/{p['counts'].get('responses', 0)} {p['secs']:.0f}s"
                for p in future.result()
            )
            logger.info("[%d/%d] %s: %s", finished, len(todo), warc_key(warc_path), summary)
    if failures:
        raise RuntimeError(f"{len(failures)} WARCs failed; rerun to retry them: {failures[:10]}")


if __name__ == "__main__":
    main()
