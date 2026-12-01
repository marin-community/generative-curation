# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 1 of the FineWeb 400M-1x reproduction: FineWeb's base processing with datatrove's own code.

Input is the 10,364 Common Crawl WARCs of DCLM's 400M-1x pool (``experiments/distill/dclm_400m_1x.txt``),
the same WARCs ``fineweb_cc_10k`` holds the released FineWeb documents of. Each WARC is downloaded from
Common Crawl to local disk once and run through every requested variant (``fineweb_runtime.VARIANTS``:
one pinned datatrove environment per dependency snapshot) in parallel. A variant's per-WARC output
(kept documents, per-stage removals, extraction log, datatrove stats) is uploaded to
``{ROOT}/base/<variant>/<warc key>/`` with ``_SUCCESS`` last, so reruns skip finished work. Variants
that differ only in their Gopher quality filter share one extraction, whose post-language-filter
documents are kept at ``{ROOT}/pre_gopher/`` for re-running the cheap later stages.

Each WARC takes about an hour of one core per variant. Runs as CPU jobs in us-central2, which land on
v4 hosts' spare CPUs (240 vCPU / 421 GB) without taking their TPUs; keep each job modest::

    uv run iris --cluster marin job run --region us-central2 \\
        --enable-extra-resources --cpu 52 --memory 80GB --disk 60GB --max-retries 20 \\
        --no-wait --job-name fineweb-repro-pilot-0 -- \\
        python -m experiments.fineweb_repro.base --pilot --shard 0 --num-shards 4 --workers 10
"""

import argparse
import json
import logging
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from rigging.filesystem.buckets import filesystem_for

from experiments.baseline_collection.decode_warcs_clean import DOWNLOAD_DEADLINE_SECONDS, _check_content_length
from experiments.baseline_collection.download_warcs import HTTP_TIMEOUT, RETRYABLE_STATUS_CODES, _s3_to_https
from experiments.fineweb_repro.fineweb_runtime import VARIANTS, WORKDIR, FinewebRuntime, Variant, provision

logger = logging.getLogger(__name__)

ROOT = "gs://marin-us-central2/tmp/ttl=30d/fineweb_repro"
WARC_LIST = Path(__file__).resolve().parents[1] / "distill" / "dclm_400m_1x.txt"
WARC_COUNT = 10_364
WARC_PREFIX = "s3://commoncrawl/crawl-data/"
SUCCESS = "_SUCCESS"
# Spread the first wave of downloads so a host does not hit Common Crawl with every request at once.
START_STAGGER = 0.5
# Common Crawl answers a burst of parallel WARC requests with 503s; a fleet of hosts stays well under that
# by capping concurrent downloads per job (see --max-downloads). WARCs (~1 GB) stream to disk, never RAM.
DOWNLOAD_CHUNK = 8 << 20
DOWNLOAD_ATTEMPTS = 10
DOWNLOAD_BACKOFF_CAP = 300.0

# Pilot: 8 dumps spanning 2013-2022, early ones without WARC-Identified-Payload-Type (python-magic fallback)
# and two inside the 2021-49..2023-40 range FineWeb v1.1.0 re-processed; 5 evenly spaced WARCs each.
PILOT_DUMPS = (
    "CC-MAIN-2013-20",
    "CC-MAIN-2014-52",
    "CC-MAIN-2016-30",
    "CC-MAIN-2017-43",
    "CC-MAIN-2019-18",
    "CC-MAIN-2020-40",
    "CC-MAIN-2021-49",
    "CC-MAIN-2022-40",
)
PILOT_WARCS_PER_DUMP = 5


def warc_paths() -> list[str]:
    paths = [line.strip() for line in WARC_LIST.read_text().splitlines() if line.strip()]
    if len(paths) != WARC_COUNT or len(set(paths)) != WARC_COUNT:
        raise ValueError(f"expected {WARC_COUNT} distinct WARCs in {WARC_LIST}, found {len(paths)}")
    if not all(p.startswith(WARC_PREFIX) for p in paths):
        raise ValueError(f"unexpected WARC path prefix in {WARC_LIST}")
    return sorted(paths)


def dump_of(warc_path: str) -> str:
    return warc_path[len(WARC_PREFIX) :].split("/")[0]


def warc_key(warc_path: str) -> str:
    """``<dump>/<segment>/<file stem>``. The stem alone is not unique: 2014 crawls reuse file names across segments."""
    dump, segments, segment, warc, name = warc_path[len(WARC_PREFIX) :].split("/")
    if segments != "segments" or warc != "warc" or not name.endswith(".warc.gz"):
        raise ValueError(f"unexpected WARC path layout: {warc_path}")
    return f"{dump}/{segment}/{name.removesuffix('.warc.gz')}"


def pilot_selection(paths: list[str]) -> list[str]:
    selected = []
    for dump in PILOT_DUMPS:
        in_dump = [p for p in paths if dump_of(p) == dump]
        step = len(in_dump) // PILOT_WARCS_PER_DUMP
        selected += in_dump[::step][:PILOT_WARCS_PER_DUMP]
    return selected


def output_url(variant: str, warc_path: str) -> str:
    return f"{ROOT}/base/{variant}/{warc_key(warc_path)}"


def completed(variant: str) -> set[str]:
    """``warc_key`` of every WARC this variant has finished."""
    fs, path = filesystem_for(f"{ROOT}/base/{variant}")
    return {p[len(path) + 1 :].removesuffix(f"/{SUCCESS}") for p in fs.glob(f"{path}/*/*/*/{SUCCESS}")}


def upload_dir(local: Path, url: str) -> None:
    """Upload every file under ``local`` to ``url/<relative path>`` (file by file, so nothing nests)."""
    fs, path = filesystem_for(url)
    for file in sorted(p for p in local.rglob("*") if p.is_file()):
        fs.put(str(file), f"{path}/{file.relative_to(local)}")


def write_marker(url: str, payload: dict) -> None:
    fs, path = filesystem_for(f"{url}/{SUCCESS}")
    with fs.open(path, "w") as f:
        f.write(json.dumps(payload))


def _stage_variant_upload(result_dir: Path, gopher: str, staging: Path) -> None:
    """Lay out one variant's files as ``removed/<stage>``, ``output/``, ``extraction_log``, ``logs/``."""
    shared, filters = result_dir / "shared", result_dir / "gopher" / gopher
    for stage_dir in (shared / "removed").iterdir():
        shutil.copytree(stage_dir, staging / "removed" / stage_dir.name)
    for stage_dir in (filters / "removed").iterdir():
        shutil.copytree(stage_dir, staging / "removed" / stage_dir.name)
    shutil.copytree(filters / "output", staging / "output")
    shutil.copytree(shared / "logs", staging / "logs" / "extraction")
    shutil.copytree(filters / "logs", staging / "logs" / "filters")
    if (shared / "extraction_log.jsonl.gz").exists():
        shutil.copy(shared / "extraction_log.jsonl.gz", staging / "extraction_log.jsonl.gz")


def pre_gopher_url(variant: Variant, warc_path: str) -> str:
    timeout = "" if variant.extraction_timeout is None else f"_timeout{variant.extraction_timeout}"
    return f"{ROOT}/pre_gopher/{variant.snapshot[:10]}{timeout}/{warc_key(warc_path)}.jsonl.gz"


def _run_group(
    runtime: FinewebRuntime, variants: list[Variant], warc_path: str, local_warc: Path, work: Path
) -> list[dict]:
    """One extraction, then each variant's Gopher version over it; uploads every variant."""
    group = Path(tempfile.mkdtemp(dir=work))
    log_path = group / "runner.log"
    first = variants[0]
    gophers = tuple(dict.fromkeys(v.gopher for v in variants))
    try:
        result = runtime.run_warc(
            local_warc, warc_path, dump_of(warc_path), group / "out", first.extraction_timeout, gophers, log_path
        )
    except RuntimeError:
        names = "+".join(v.name for v in variants)
        fs, path = filesystem_for(f"{ROOT}/failures/{names}/{warc_key(warc_path)}.log")
        fs.put(str(log_path), path)
        raise
    fs, path = filesystem_for(pre_gopher_url(first, warc_path))
    fs.put(str(group / "out" / "shared" / "pre_gopher" / "00000.jsonl.gz"), path)
    payloads = []
    for variant in variants:
        staging = group / f"upload_{variant.name}"
        _stage_variant_upload(group / "out", variant.gopher, staging)
        shutil.copy(log_path, staging / "runner.log")
        url = output_url(variant.name, warc_path)
        upload_dir(staging, url)
        payload = {
            "warc": warc_path,
            "variant": variant.name,
            "extraction_timeout": variant.extraction_timeout,
            "gopher": variant.gopher,
            "docs_read": result.docs_read,
            "docs_kept": result.docs_kept[variant.gopher],
            "secs": result.secs,
            "runtime": runtime.provenance,
        }
        write_marker(url, payload)
        payloads.append(payload)
    return payloads


def download_warc(warc_path: str, destination: Path) -> None:
    """Stream a WARC from Common Crawl to ``destination``, retrying 429/503, stalls, and truncation."""
    url = _s3_to_https(warc_path)
    for attempt in range(DOWNLOAD_ATTEMPTS):
        delay = min(DOWNLOAD_BACKOFF_CAP, 5.0 * 2**attempt)
        try:
            with requests.get(url, stream=True, timeout=HTTP_TIMEOUT) as response:
                if response.status_code in RETRYABLE_STATUS_CODES:
                    logger.warning(
                        "HTTP %d on %s (attempt %d); retrying in %.0fs",
                        response.status_code,
                        warc_path,
                        attempt + 1,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                response.raise_for_status()
                start, written = time.monotonic(), 0
                with open(destination, "wb") as f:
                    for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK):
                        f.write(chunk)
                        written += len(chunk)
                        if time.monotonic() - start > DOWNLOAD_DEADLINE_SECONDS:
                            raise requests.exceptions.RequestException(f"exceeded {DOWNLOAD_DEADLINE_SECONDS}s")
                _check_content_length(response, written, warc_path)
                return
        except requests.exceptions.RequestException as e:
            logger.warning("download of %s failed (attempt %d): %s; retrying in %.0fs", warc_path, attempt + 1, e, delay)
            time.sleep(delay)
    raise RuntimeError(f"failed to download {warc_path} after {DOWNLOAD_ATTEMPTS} attempts")


def process_warc(
    warc_path: str,
    variants: list[Variant],
    runtimes: dict[str, FinewebRuntime],
    scratch: Path,
    delay: float,
    download_slots: threading.Semaphore,
) -> list[dict]:
    time.sleep(delay)
    work = Path(tempfile.mkdtemp(dir=scratch))
    try:
        local_warc = work / "in" / warc_path.rsplit("/", 1)[1]
        local_warc.parent.mkdir()
        with download_slots:
            download_warc(warc_path, local_warc)
        groups: dict[tuple, list[Variant]] = {}
        for variant in variants:
            groups.setdefault(variant.extraction_key, []).append(variant)
        with ThreadPoolExecutor(len(groups)) as pool:
            futures = [
                pool.submit(_run_group, runtimes[vs[0].snapshot], vs, warc_path, local_warc, work)
                for vs in groups.values()
            ]
            return [payload for f in futures for payload in f.result()]
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pilot", action="store_true", help=f"Only {len(PILOT_DUMPS)} dumps x {PILOT_WARCS_PER_DUMP}.")
    parser.add_argument("--shard", type=int, default=0, help="Interleaved shard of the selection.")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Process only the first N selected WARCs (smoke test).")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=sorted(VARIANTS))
    parser.add_argument("--workers", type=int, required=True, help="WARCs in flight; each runs all variants.")
    parser.add_argument("--max-downloads", type=int, default=3, help="Concurrent Common Crawl downloads per job.")
    parser.add_argument("--workdir", type=Path, default=WORKDIR)
    args = parser.parse_args()

    paths = warc_paths()
    selected = (pilot_selection(paths) if args.pilot else paths)[args.shard :: args.num_shards]
    if args.limit is not None:
        selected = selected[: args.limit]
    variants = [VARIANTS[name] for name in args.variants]
    runtimes = {snapshot: provision(args.workdir, snapshot) for snapshot in sorted({v.snapshot for v in variants})}

    done = {v.name: completed(v.name) for v in variants}
    todo = []
    for warc_path in selected:
        pending = [v for v in variants if warc_key(warc_path) not in done[v.name]]
        if pending:
            todo.append((warc_path, pending))
    logger.info("%d WARCs selected, %d with unfinished variants", len(selected), len(todo))

    scratch = args.workdir / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    failures = []
    download_slots = threading.BoundedSemaphore(args.max_downloads)
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {
            pool.submit(
                process_warc, w, vs, runtimes, scratch, START_STAGGER * i if i < args.workers else 0.0, download_slots
            ): w
            for i, (w, vs) in enumerate(todo)
        }
        for finished, future in enumerate(as_completed(futures), start=1):
            warc_path = futures[future]
            if future.exception() is not None:
                failures.append(warc_path)
                logger.error("Failed %s: %s", warc_path, future.exception())
                continue
            summary = ", ".join(
                f"{p['variant']} {p['docs_read']}->{p['docs_kept']} {p['secs']:.0f}s" for p in future.result()
            )
            logger.info("[%d/%d] %s: %s", finished, len(todo), warc_key(warc_path), summary)
    if failures:
        raise RuntimeError(f"{len(failures)} WARCs failed; rerun to retry them: {failures[:10]}")


if __name__ == "__main__":
    main()
