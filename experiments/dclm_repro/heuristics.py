# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 1 of the DCLM-Baseline 400M-1x reproduction: RefinedWeb heuristics with DCLM's own code.

Input is DCLM-Pool, DCLM's own resiliparse extraction of the 400M-1x competition WARCs (10,306 files).
Each file is downloaded from Common Crawl to local disk and run through ``dclm_baseline_refinedweb.yaml``
with DCLM's ``process_single_file`` in the pinned runtime. Survivors, DCLM's per-file stats, and the
file's input record IDs go to GCS; the raw pool is never stored.

Runs on preemptible v4 TPU hosts for their CPUs (240 vCPU / 400 GB); the TPU itself is unused::

    uv run iris --cluster marin job run --tpu v4-8 --preemptible --region us-central2 \\
        --enable-extra-resources --cpu 200 --memory 360GB --disk 80GB --max-retries 50 \\
        --no-wait --job-name dclm-repro-heur-0 -- \\
        python -m experiments.dclm_repro.heuristics --shard 0 --num-shards 4 --workers 150
"""

import argparse
import logging
from pathlib import Path

from experiments.baseline_collection.download_warcs import _download_warc_bytes_from_cc
from experiments.dclm_repro.dclm_runtime import HEURISTICS_ASSETS, HEURISTICS_YAML, provision
from experiments.dclm_repro.stage import ROOT, Stage, run_stage

logger = logging.getLogger(__name__)

# The pinned DCLM lists pool files as s3://commoncrawl/contrib/datacomp/DCLM-pool/<relpath>; Common
# Crawl has since moved them under DCLM-pool/jsonl/.
POOL_SOURCE_PREFIX = "s3://commoncrawl/contrib/datacomp/DCLM-pool/jsonl/"


def _fetch_from_common_crawl(relpath: str, local: Path) -> None:
    local.write_bytes(_download_warc_bytes_from_cc(POOL_SOURCE_PREFIX + relpath))


HEURISTICS = Stage(
    root=f"{ROOT}/heuristics",
    yaml=HEURISTICS_YAML,
    fetch=_fetch_from_common_crawl,
    write_record_ids=True,
)


def select_relpaths(all_relpaths: list[str], shard: int, num_shards: int, sample: int | None) -> list[str]:
    """Interleaved shard of the pool, optionally an evenly spaced sample across crawls."""
    relpaths = sorted(all_relpaths)
    if sample is not None:
        step = len(relpaths) // sample
        relpaths = relpaths[::step][:sample]
    return relpaths[shard::num_shards]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--sample", type=int, help="Process only this many pool files, evenly spaced (pilot).")
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--workdir", type=Path, default=Path("/tmp/dclm_repro"))
    args = parser.parse_args()

    runtime = provision(args.workdir, HEURISTICS_ASSETS)
    relpaths = select_relpaths(runtime.pool_relpaths(), args.shard, args.num_shards, args.sample)
    run_stage(HEURISTICS, runtime, relpaths, args.workers, args.workdir / "scratch")


if __name__ == "__main__":
    main()
