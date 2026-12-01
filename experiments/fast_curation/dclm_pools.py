# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build Atlantic-CC versions of the DCLM competition pools from the 8M run's cascade output.

Each DCLM pool (``data/competition_pools/raw_warcs/<scale>.txt`` in mlfoundations/dclm) is a WARC
list. Every WARC in every pool already has a cascade output under the fused spec's ``kept/``, so a
pool is a subset of those files, deduplicated on its own with the 8M run's rdedup code (c075).

Steps:

- ``manifests`` (laptop): fetch the pinned WARC lists and write one WARC-hash manifest per pool.
- ``init`` (in-region job): list ``kept/`` once, then freeze one rdedup plan per pool.

    uv run python -m experiments.fast_curation.dclm_pools manifests
    uv run iris --cluster marin job run --region us-central2 --cpu 8 --memory 16GB \\
      --enable-extra-resources --priority batch --max-retries 1 --no-wait --job-name dclm-pools-init -- \\
      python -m experiments.fast_curation.dclm_pools init --scales 400m-1x 1b-1x

Then one ``rdedup.launcher run`` per pool with ``--run-root`` from ``run_root(scale)``.
"""

import argparse
import hashlib
import logging
import os
import subprocess
import sys
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq
import requests
from google.cloud import storage
from rigging.filesystem.storage_path import StoragePath

from experiments.fast_curation.spec import get_spec

logger = logging.getLogger(__name__)

# Last commit touching data/competition_pools/raw_warcs (2025-03-18).
DCLM_COMMIT = "db3976f47c698163f291735f1df749aafe4d6baa"
DCLM_LIST_URL = (
    f"https://raw.githubusercontent.com/mlfoundations/dclm/{DCLM_COMMIT}/data/competition_pools/raw_warcs/{{scale}}.txt"
)
SCALES = ("400m-1x", "1b-1x", "3b-1x", "7b-1x", "7b-2x")
EXPECTED_WARCS = {"400m-1x": 10_364, "1b-1x": 36_241, "3b-1x": 72_482, "7b-1x": 173_471, "7b-2x": 346_942}
SPEC = "lpv11_fastpipe_v2_1_fused"
BUCKET = "gs://marin-us-central2"
ROOT = f"{BUCKET}/documents/atlantic_cc_dclm_pools"
RUN_ROOT = f"{BUCKET}/tmp/ttl=14d/rdedup/dclm-pools"


def manifest_path(scale: str) -> str:
    return f"{ROOT}/manifests/{scale}.warc_hashes.txt"


def output_root(scale: str) -> str:
    return f"{ROOT}/{scale}"


def run_root(scale: str) -> str:
    return f"{RUN_ROOT}/{scale}"


def warc_hash(warc_path: str) -> str:
    """The fused spec's per-WARC key: sha256 of the full ``s3://commoncrawl/...`` path, 12 hex digits."""
    return hashlib.sha256(warc_path.encode()).hexdigest()[:12]


def manifests(scales: list[str]) -> None:
    for scale in scales:
        response = requests.get(DCLM_LIST_URL.format(scale=scale), timeout=120)
        response.raise_for_status()
        warcs = [line.strip() for line in response.text.splitlines() if line.strip()]
        hashes = sorted({warc_hash(w) for w in warcs})
        if len(warcs) != EXPECTED_WARCS[scale] or len(hashes) != len(warcs):
            raise ValueError(f"{scale}: {len(warcs)} WARCs, {len(hashes)} distinct hashes")
        header = f"# DCLM {scale} raw_warcs @ {DCLM_COMMIT}: {len(warcs)} WARCs\n"
        StoragePath(manifest_path(scale)).write_bytes((header + "\n".join(hashes) + "\n").encode())
        logger.info("%s: %d WARC hashes -> %s", scale, len(hashes), manifest_path(scale))


def _write_listing(path: str) -> int:
    """Write the (path, size) parquet of the fused ``kept/`` that ``rdedup.launcher init --listing`` reads."""
    kept = f"{get_spec(SPEC).namespace(BUCKET)}/kept/"
    bucket, prefix = kept.removeprefix("gs://").split("/", 1)
    blobs = storage.Client().list_blobs(bucket, prefix=prefix, fields="items(name,size),nextPageToken", page_size=5000)
    rows = [(f"gs://{bucket}/{b.name}", int(b.size)) for b in blobs if b.name.endswith(".parquet")]
    pq.write_table(pa.table({"path": [r[0] for r in rows], "size": [r[1] for r in rows]}), path)
    return len(rows)


def init(scales: list[str]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        listing = os.path.join(tmp, "kept_listing.parquet")
        logger.info("listed %d kept files", _write_listing(listing))
        for scale in scales:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "experiments.fast_curation.rdedup.launcher",
                    "init",
                    "--run-root",
                    run_root(scale),
                    "--output-root",
                    output_root(scale),
                    "--spec",
                    SPEC,
                    "--bucket",
                    BUCKET,
                    "--listing",
                    listing,
                    "--warc-hashes",
                    manifest_path(scale),
                    "--expect-files",
                    str(EXPECTED_WARCS[scale]),
                    "--rules",
                    "c075",
                ],
                check=True,
            )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["manifests", "init"])
    ap.add_argument("--scales", nargs="+", choices=SCALES, default=list(SCALES))
    a = ap.parse_args()
    {"manifests": manifests, "init": init}[a.step](a.scales)


if __name__ == "__main__":
    main()
