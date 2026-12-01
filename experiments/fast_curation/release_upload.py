# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Upload a release from GCS to the Common Crawl bucket, resumably, without moving AWS credentials.

``--release`` picks the release (see ``release_regroup.release_paths``). Its paths file lists every
published key (for example ``projects/marin/atlantic-cc-400m-1x-v1.0/data-parquet/crawl=.../*.parquet``);
the GCS copy of a key is the release's ``out`` plus the key minus its published prefix. Two steps per
round:

1. ``presign`` (on the laptop, with a long-lived IAM user key): picks the keys (``--crawls`` or
   ``--all``), drops the ones already uploaded, and writes one pre-signed PUT URL per key to
   ``STAGE/urls/<release>/<round>.json``::

       AWS_PROFILE=atlantic-cc-upload uv run --with boto3 python -m \
           experiments.fast_curation.release_upload presign --release 400m-1x --all --extras --round full

2. ``upload`` (in-region Iris job): streams each object from GCS to its URL and writes a done marker
   under ``<out>_upload_done`` with the uploaded size. ``--shard i --num-shards n`` splits a round across jobs.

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

from experiments.fast_curation.release_regroup import (
    CLEAN_PATHS_FILE,
    MANIFEST_FILE,
    PATHS_FILE,
    RELEASE_NAMES,
    ReleasePaths,
    release_paths,
)

logger = logging.getLogger(__name__)

STAGE = "gs://marin-us-central2/tmp/ttl=14d/release_upload"
S3_BUCKET = "commoncrawl"
S3_REGION = "us-east-1"  # the bucket's region; a profile's saved region must not leak into the signature
# Sign with a long-lived IAM user key: a URL signed with session credentials (``aws login``) dies with
# the session token, ~15 min, whatever ExpiresIn says.
PRESIGN_SECONDS = 24 * 3600
UPLOAD_THREADS = 16
PUT_ATTEMPTS = 6
PUT_RETRY_SECONDS = 10
EXTRAS = (PATHS_FILE, CLEAN_PATHS_FILE, MANIFEST_FILE)


def _gcs_path(release: ReleasePaths, key: str) -> str:
    return f"{release.out}{key.removeprefix(release.published_prefix)}"


def _done_root(release: ReleasePaths) -> str:
    return f"{release.out}_upload_done"


def _done_marker(release: ReleasePaths, key: str) -> str:
    return f"{_done_root(release)}/{key}.json"


def _done_keys(release: ReleasePaths) -> set[str]:
    prefix = f"{_done_root(release)}/"
    return {str(m).removeprefix(prefix).removesuffix(".json") for m in StoragePath(f"{prefix}**/*.json").glob()}


def _urls_path(release_name: str, round_name: str) -> str:
    return f"{STAGE}/urls/{release_name}/{round_name}.json"


def _release_keys(release: ReleasePaths) -> list[str]:
    with StoragePath(f"{release.out}/{PATHS_FILE}").open("rb") as fh:
        return gzip.decompress(fh.read()).decode().split()


def _crawl_of(key: str) -> str:
    (part,) = [p for p in key.split("/") if p.startswith("crawl=")]
    return part.removeprefix("crawl=")


def select_keys(release: ReleasePaths, crawls: list[str] | None, extras: bool) -> list[str]:
    """Published keys of the chosen crawls (all when *crawls* is None) not uploaded yet."""
    keys = _release_keys(release)
    if crawls is not None:
        unknown = set(crawls) - {_crawl_of(k) for k in keys}
        if unknown:
            raise ValueError(f"no such crawls in the release: {sorted(unknown)}")
        keys = [k for k in keys if _crawl_of(k) in crawls]
    if extras:
        keys += [f"{release.published_prefix}/{name}" for name in EXTRAS]
    done = _done_keys(release)
    return [k for k in keys if k not in done]


def presign(release_name: str, crawls: list[str] | None, extras: bool, round_name: str) -> None:
    import boto3  # noqa: PLC0415  # laptop-only step; boto3 is not a project dependency

    keys = select_keys(release_paths(release_name), crawls, extras)
    s3 = boto3.client("s3", region_name=S3_REGION)
    urls = {
        k: s3.generate_presigned_url("put_object", Params={"Bucket": S3_BUCKET, "Key": k}, ExpiresIn=PRESIGN_SECONDS)
        for k in keys
    }
    with StoragePath(_urls_path(release_name, round_name)).open("w") as fh:
        json.dump(urls, fh)
    print(f"round {round_name}: {len(urls)} pre-signed PUT URLs (valid up to {PRESIGN_SECONDS // 3600} h)")


def _put(key: str, url: str, body: bytes) -> requests.Response:
    """PUT *body*, retrying failed attempts and dropped connections.

    S3's error body is logged because the status alone is opaque. The last attempt's error propagates.
    """
    for attempt in range(1, PUT_ATTEMPTS + 1):
        last = attempt == PUT_ATTEMPTS
        try:
            response = requests.put(url, data=body, timeout=3600)
        except (requests.ConnectionError, requests.Timeout) as e:
            if last:
                raise
            logger.warning("PUT %s attempt %d: %s", key, attempt, e)
            time.sleep(PUT_RETRY_SECONDS * attempt)
            continue
        if response.ok:
            return response
        logger.warning("PUT %s attempt %d: HTTP %d %s", key, attempt, response.status_code, response.text[:500])
        if last:
            response.raise_for_status()
        time.sleep(PUT_RETRY_SECONDS * attempt)
    raise AssertionError("unreachable")


def _upload_one(release: ReleasePaths, key: str, url: str) -> int:
    # Read the whole object first: a GCS read stall mid-stream makes S3 drop the PUT (400 RequestTimeout).
    body = StoragePath(_gcs_path(release, key)).read_bytes()
    response = _put(key, url, body)
    StoragePath(_done_marker(release, key)).write_bytes(
        json.dumps({"key": key, "bytes": len(body), "etag": response.headers.get("ETag")}).encode()
    )
    return len(body)


def upload(release_name: str, round_name: str, shard: int, num_shards: int) -> None:
    release = release_paths(release_name)
    with StoragePath(_urls_path(release_name, round_name)).open("r") as fh:
        urls = json.load(fh)
    done = _done_keys(release)
    todo = sorted(k for i, k in enumerate(sorted(urls)) if i % num_shards == shard and k not in done)
    logger.info("round %s shard %d/%d: %d objects to upload", round_name, shard, num_shards, len(todo))
    start, total = time.time(), 0
    with concurrent.futures.ThreadPoolExecutor(UPLOAD_THREADS) as ex:
        for n, size in enumerate(ex.map(lambda k: _upload_one(release, k, urls[k]), todo), 1):
            total += size
            if n % 20 == 0 or n == len(todo):
                rate = total / max(time.time() - start, 1) / 1e6
                logger.info("uploaded %d/%d objects, %.1f GB, %.0f MB/s", n, len(todo), total / 1e9, rate)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["presign", "upload"])
    ap.add_argument("--release", required=True, choices=RELEASE_NAMES)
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
        presign(a.release, a.crawls, a.extras, a.round)
    else:
        upload(a.release, a.round, a.shard, a.num_shards)


if __name__ == "__main__":
    main()
