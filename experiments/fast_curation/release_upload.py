# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Upload the release from GCS to the Common Crawl bucket, resumably, without moving AWS credentials.

The release's paths file lists every published key (``projects/atlantic-cc/v1.0/crawl=.../*.parquet``);
the GCS copy of a key is ``RELEASE`` plus the key minus ``PUBLISHED_PREFIX``. Two steps per round:

1. ``presign`` (on the laptop, after ``aws login``): picks the keys (``--crawls`` or ``--all``), drops
   the ones already uploaded, and writes one pre-signed PUT URL per key to ``STAGE/urls/<round>.json``::

       uv run --with boto3 python -m experiments.fast_curation.release_upload presign --all --round full

2. ``upload`` (in-region Iris job): streams each object from GCS to its URL and writes a done marker
   under ``DONE`` with the uploaded size. ``--shard i --num-shards n`` splits a round across jobs.

A round can be repeated: keys with a done marker are skipped in both steps. ``--extras`` adds the
paths files and manifest, which sit next to the hive prefix and belong in the final round only.
"""

import argparse
import concurrent.futures
import gzip
import json
import logging
import time

import requests
from rigging.filesystem.storage_path import StoragePath

from experiments.fast_curation.release_regroup import OUT, PUBLISHED_PREFIX, VERSION

logger = logging.getLogger(__name__)

RELEASE = OUT
STAGE = "gs://marin-us-central2/tmp/ttl=14d/release_upload"
DONE = f"{RELEASE}_upload_done"
S3_BUCKET = "commoncrawl"
PRESIGN_SECONDS = 12 * 3600
UPLOAD_THREADS = 16
EXTRAS = (f"{VERSION}.parquet.paths.gz", f"{VERSION}.clean.parquet.paths.gz", f"{VERSION}.manifest.json")


def _gcs_path(key: str) -> str:
    return f"{RELEASE}{key.removeprefix(PUBLISHED_PREFIX)}"


def _done_marker(key: str) -> str:
    return f"{DONE}/{key}.json"


def _done_keys() -> set[str]:
    prefix = f"{DONE}/"
    return {str(m).removeprefix(prefix).removesuffix(".json") for m in StoragePath(f"{DONE}/**/*.json").glob()}


def _release_keys() -> list[str]:
    with StoragePath(f"{RELEASE}/{VERSION}.parquet.paths.gz").open("rb") as fh:
        return gzip.decompress(fh.read()).decode().split()


def select_keys(crawls: list[str] | None, extras: bool) -> list[str]:
    """Published keys of the chosen crawls (all when *crawls* is None) not uploaded yet."""
    keys = _release_keys()
    if crawls is not None:
        wanted = {f"crawl={c}" for c in crawls}
        unknown = wanted - {k.split("/")[3] for k in keys}
        if unknown:
            raise ValueError(f"no such crawls in the release: {sorted(unknown)}")
        keys = [k for k in keys if k.split("/")[3] in wanted]
    if extras:
        keys += [f"{PUBLISHED_PREFIX}/{name}" for name in EXTRAS]
    done = _done_keys()
    return [k for k in keys if k not in done]


def presign(crawls: list[str] | None, extras: bool, round_name: str) -> None:
    import boto3  # noqa: PLC0415  # laptop-only step; boto3 is not a project dependency

    keys = select_keys(crawls, extras)
    s3 = boto3.client("s3")
    urls = {
        k: s3.generate_presigned_url("put_object", Params={"Bucket": S3_BUCKET, "Key": k}, ExpiresIn=PRESIGN_SECONDS)
        for k in keys
    }
    with StoragePath(f"{STAGE}/urls/{round_name}.json").open("w") as fh:
        json.dump(urls, fh)
    print(f"round {round_name}: {len(urls)} pre-signed PUT URLs (valid up to {PRESIGN_SECONDS // 3600} h)")


def _upload_one(key: str, url: str) -> int:
    path = StoragePath(_gcs_path(key))
    size = path.size()
    with path.open("rb") as fh:
        response = requests.put(url, data=fh, headers={"Content-Length": str(size)}, timeout=3600)
    response.raise_for_status()
    StoragePath(_done_marker(key)).write_bytes(
        json.dumps({"key": key, "bytes": size, "etag": response.headers.get("ETag")}).encode()
    )
    return size


def upload(round_name: str, shard: int, num_shards: int) -> None:
    with StoragePath(f"{STAGE}/urls/{round_name}.json").open("r") as fh:
        urls = json.load(fh)
    done = _done_keys()
    todo = sorted(k for i, k in enumerate(sorted(urls)) if i % num_shards == shard and k not in done)
    logger.info("round %s shard %d/%d: %d objects to upload", round_name, shard, num_shards, len(todo))
    start, total = time.time(), 0
    with concurrent.futures.ThreadPoolExecutor(UPLOAD_THREADS) as ex:
        for n, size in enumerate(ex.map(lambda k: _upload_one(k, urls[k]), todo), 1):
            total += size
            if n % 20 == 0 or n == len(todo):
                rate = total / max(time.time() - start, 1) / 1e6
                logger.info("uploaded %d/%d objects, %.1f GB, %.0f MB/s", n, len(todo), total / 1e9, rate)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["presign", "upload"])
    ap.add_argument("--round", required=True, help="Name of this upload round (its URL file).")
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--crawls", nargs="+", help="Upload only these crawls.")
    which.add_argument("--all", action="store_true", help="Upload every crawl.")
    ap.add_argument("--extras", action="store_true", help="Also upload the paths files and manifest.")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    a = ap.parse_args()
    if a.step == "presign":
        if not a.crawls and not a.all:
            ap.error("presign needs --crawls or --all")
        presign(a.crawls, a.extras, a.round)
    else:
        upload(a.round, a.shard, a.num_shards)


if __name__ == "__main__":
    main()
