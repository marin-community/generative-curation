# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Per-file driver shared by the DCLM-processing stages of the 400M-1x reproduction.

A stage applies one DCLM pipeline yaml to many JSONL files with DCLM's ``process_single_file``. Each input
file is fetched to local disk, processed in the pinned runtime, and its outputs uploaded under the stage's
GCS root with DCLM's own ``processed_data/`` and ``stats/`` layout. The stats object is uploaded last and
marks a file complete, so rerunning a stage skips finished files.
"""

import logging
import shutil
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from rigging.filesystem.buckets import filesystem_for

from experiments.dclm_repro.dclm_runtime import DclmRuntime

logger = logging.getLogger(__name__)

ROOT = "gs://marin-us-central2/tmp/ttl=30d/dclm_400m_1x_repro"
# Spread the first wave of downloads so a fleet of hosts does not hit Common Crawl at the same instant.
START_STAGGER = 0.3


@dataclass(frozen=True)
class Stage:
    root: str
    """GCS root holding ``processed_data/``, ``stats/``, ``record_ids/``, and ``failures/``."""
    yaml: str
    """DCLM pipeline yaml, relative to the DCLM repository."""
    fetch: Callable[[str, Path], None]
    """Writes the input file for a relpath to a local path."""
    write_record_ids: bool = False
    """Also upload each input file's WARC-Record-IDs (stage 1 only)."""

    def shard_name(self, relpath: str) -> str:
        """DCLM's own output naming (``processor._get_output_paths``)."""
        return relpath.replace("_processed.jsonl", ".jsonl").split(".jsonl")[0]

    def processed_url(self, relpath: str) -> str:
        return f"{self.root}/processed_data/{self.shard_name(relpath)}_processed.jsonl.gz"

    def stats_url(self, relpath: str) -> str:
        return f"{self.root}/stats/{self.shard_name(relpath)}_stats.jsonl"

    def record_ids_url(self, relpath: str) -> str:
        return f"{self.root}/record_ids/{self.shard_name(relpath)}.txt.gz"

    def failure_url(self, relpath: str) -> str:
        return f"{self.root}/failures/{self.shard_name(relpath)}.log"

    def completed_shards(self) -> set[str]:
        fs, path = filesystem_for(f"{self.root}/stats")
        if not fs.exists(path):
            return set()
        return {p[len(path) + 1 :].removesuffix("_stats.jsonl") for p in fs.find(path)}


def upload(local: Path, url: str) -> None:
    fs, path = filesystem_for(url)
    fs.put(str(local), path)


def download(url: str, local: Path) -> None:
    fs, path = filesystem_for(url)
    fs.get(path, str(local))


def _process_one(
    stage: Stage, runtime: DclmRuntime, relpath: str, scratch: Path, start_delay: float
) -> tuple[int, int, float]:
    time.sleep(start_delay)
    work = Path(tempfile.mkdtemp(dir=scratch))
    try:
        input_root = work / "in"
        local_input = input_root / relpath
        local_input.parent.mkdir(parents=True)
        stage.fetch(relpath, local_input)
        record_ids = work / "record_ids.txt.gz" if stage.write_record_ids else None
        log_path = work / "dclm.log"
        try:
            result = runtime.run_file(stage.yaml, input_root, relpath, work / "out", log_path, record_ids)
        except RuntimeError:
            upload(log_path, stage.failure_url(relpath))
            raise
        if record_ids is not None:
            upload(record_ids, stage.record_ids_url(relpath))
        upload(result.output_path, stage.processed_url(relpath))
        upload(result.stats_path, stage.stats_url(relpath))
        return result.pages_in, result.pages_out, result.secs
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_stage(stage: Stage, runtime: DclmRuntime, relpaths: list[str], workers: int, scratch: Path) -> None:
    """Process every relpath not yet complete; raise after the pass if any failed."""
    done = stage.completed_shards()
    todo = [r for r in relpaths if stage.shard_name(r) not in done]
    logger.info("%d files, %d already done, %d to process", len(relpaths), len(relpaths) - len(todo), len(todo))
    scratch.mkdir(parents=True, exist_ok=True)
    failures = []
    pages_in = pages_out = 0
    with ThreadPoolExecutor(workers) as pool:
        futures = {
            pool.submit(_process_one, stage, runtime, r, scratch, START_STAGGER * i if i < workers else 0.0): r
            for i, r in enumerate(todo)
        }
        for finished, future in enumerate(as_completed(futures), start=1):
            relpath = futures[future]
            if future.exception() is not None:
                failures.append(relpath)
                logger.error("Failed %s: %s", relpath, future.exception())
                continue
            n_in, n_out, secs = future.result()
            pages_in += n_in
            pages_out += n_out
            logger.info("[%d/%d] %s: %d -> %d pages in %.0fs", finished, len(todo), relpath, n_in, n_out, secs)
    logger.info(
        "Done: %d -> %d pages (%.1f%% kept), %d failures",
        pages_in,
        pages_out,
        100 * pages_out / max(pages_in, 1),
        len(failures),
    )
    if failures:
        raise RuntimeError(f"{len(failures)} files failed; rerun to retry them: {failures[:10]}")
