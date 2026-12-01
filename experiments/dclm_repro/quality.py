# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 3 of the DCLM-Baseline 400M-1x reproduction: DCLM's fastText OH-2.5+ELI5 quality filter.

Applies DCLM's own ``fasttext_filter.yaml`` (enricher + ``quality_filter`` at 0.018112) to each file.
``--input bff`` filters the deduplicated pool (the reproduction); ``--input heuristics`` filters the
pre-dedup pool, a no-dedup variant that isolates how much the dedup scope matters. Each fastText worker
holds the 2.4 GB model, so use fewer workers than stage 1::

    uv run iris --cluster marin job run --tpu v4-8 --preemptible --region us-central2 \\
        --enable-extra-resources --cpu 200 --memory 360GB --disk 80GB --max-retries 20 \\
        --no-wait --job-name dclm-repro-quality -- \\
        python -m experiments.dclm_repro.quality --input bff --workers 90
"""

import argparse
import logging
from pathlib import Path

from rigging.filesystem.buckets import filesystem_for

from experiments.dclm_repro.dclm_runtime import QUALITY_FILTER_YAML, QUALITY_MODEL, provision
from experiments.dclm_repro.stage import ROOT, Stage, download, run_stage

logger = logging.getLogger(__name__)

INPUT_ROOTS = {
    "bff": f"{ROOT}/bff/processed_data",
    "heuristics": f"{ROOT}/heuristics/processed_data",
}
OUTPUT_ROOTS = {
    "bff": f"{ROOT}/quality",
    "heuristics": f"{ROOT}/quality_nodedup",
}


def list_relpaths(input_root: str) -> list[str]:
    fs, root = filesystem_for(input_root)
    return sorted(path[len(root) + 1 :] for path in fs.find(root))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", choices=sorted(INPUT_ROOTS), required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--workdir", type=Path, default=Path("/tmp/dclm_repro_quality"))
    args = parser.parse_args()

    input_root = INPUT_ROOTS[args.input]
    stage = Stage(
        root=OUTPUT_ROOTS[args.input],
        yaml=QUALITY_FILTER_YAML,
        fetch=lambda relpath, local: download(f"{input_root}/{relpath}", local),
    )
    runtime = provision(args.workdir, (QUALITY_MODEL,))
    run_stage(stage, runtime, list_relpaths(input_root), args.workers, args.workdir / "scratch")


if __name__ == "__main__":
    main()
