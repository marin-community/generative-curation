# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Diagnostic: datatrove's Gopher quality filter on the released FineWeb documents of the pilot WARCs.

Downloads ``{ROOT}/released/fineweb_cc_pilot/<dump>.jsonl.gz`` for the pilot dumps and runs
``run_gopher_probe.py`` in one variant's pinned environment; writes ``{ROOT}/compare/gopher_probe_<variant>.json``::

    uv run iris --cluster marin job run --region us-central2 --cpu 4 --memory 16GB \\
        --enable-extra-resources --no-wait --job-name fineweb-repro-gopher-probe -- \\
        python -m experiments.fineweb_repro.gopher_probe --variant t164
"""

import argparse
import json
import logging
import subprocess
import tempfile
from pathlib import Path

from rigging.filesystem.buckets import filesystem_for

from experiments.fineweb_repro.base import PILOT_DUMPS, ROOT
from experiments.fineweb_repro.fineweb_runtime import VARIANTS, WORKDIR, provision

logger = logging.getLogger(__name__)

RUNNER = Path(__file__).with_name("run_gopher_probe.py")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    parser.add_argument("--workdir", type=Path, default=WORKDIR)
    args = parser.parse_args()

    runtime = provision(args.workdir, VARIANTS[args.variant].snapshot)
    with tempfile.TemporaryDirectory(dir=args.workdir) as tmp:
        inputs = []
        for dump in PILOT_DUMPS:
            local = Path(tmp) / f"{dump}.jsonl.gz"
            fs, path = filesystem_for(f"{ROOT}/released/fineweb_cc_pilot/{dump}.jsonl.gz")
            fs.get(path, str(local))
            inputs.append(str(local))
        completed = subprocess.run(
            [str(runtime.python), str(RUNNER), "--inputs", *inputs],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
            env=runtime.env,
        )
    result_line = next(line for line in completed.stdout.splitlines() if line.startswith("RESULT "))
    result = {"variant": args.variant, "runtime": runtime.provenance, "dumps": json.loads(result_line[len("RESULT ") :])}
    for dump, counts in result["dumps"].items():
        logger.info("%s: %s", dump, json.dumps(counts))
    fs, path = filesystem_for(f"{ROOT}/compare/gopher_probe_{args.variant}.json")
    with fs.open(path, "w") as f:
        f.write(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
