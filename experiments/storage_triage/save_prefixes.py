# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Copy GCS prefixes to a backup location in the SAME bucket, then verify the copy.

Used to save live training and validation caches out of ``tokenized/`` (and their
``raw/`` sources) before a bulk wipe. Each line of the pairs file is
``gs://bucket/src/<TAB>gs://bucket/dst/``. Source and destination must be in the same
bucket, so every copy is a server-side ``rewrite`` with no egress. Objects whose
destination already has the same size and crc32c are skipped, so a relaunch resumes.

After copying a pair, both sides are listed and compared by (relative name, size,
crc32c). One ``<log-dir>/pairs/NNNNN.json`` is written per pair and a
``<log-dir>/summary.json`` at the end; a pair is good only if ``missing`` and
``mismatched`` are both empty.

Usage (on an Iris CPU worker, so it survives a laptop disconnect)::

    python experiments/storage_triage/save_prefixes.py \
        --pairs gs://.../pairs.tsv --log-dir gs://.../save_log
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

import click
import fsspec
from google.api_core import exceptions as gcs_exceptions
from google.api_core.retry import Retry, if_exception_type
from google.cloud import storage

REWRITE_WORKERS = 32


@dataclass
class PairResult:
    src: str
    dst: str
    src_objects: int = 0
    src_bytes: int = 0
    copied: int = 0
    skipped: int = 0
    missing: list[str] = field(default_factory=list)
    mismatched: list[str] = field(default_factory=list)


def _split(url: str) -> tuple[str, str]:
    bucket, _, prefix = url.removeprefix("gs://").partition("/")
    return bucket, prefix.rstrip("/") + "/"


def _listing(client: storage.Client, bucket: str, prefix: str) -> dict[str, storage.Blob]:
    return {b.name[len(prefix) :]: b for b in client.list_blobs(bucket, prefix=prefix)}


# A rewrite is idempotent, so a transient 5xx from GCS is simply retried from the start.
_TRANSIENT = if_exception_type(
    gcs_exceptions.ServiceUnavailable,
    gcs_exceptions.InternalServerError,
    gcs_exceptions.BadGateway,
    gcs_exceptions.GatewayTimeout,
    gcs_exceptions.TooManyRequests,
)


@Retry(predicate=_TRANSIENT, initial=2.0, maximum=60.0, multiplier=2.0, deadline=900.0)
def _copy_one(dst_bucket: storage.Bucket, src_blob: storage.Blob, dst_name: str) -> None:
    dst_blob = dst_bucket.blob(dst_name)
    token, _, _ = dst_blob.rewrite(src_blob)
    while token is not None:
        token, _, _ = dst_blob.rewrite(src_blob, token=token)


def save_pair(client: storage.Client, src: str, dst: str) -> PairResult:
    src_bucket, src_prefix = _split(src)
    dst_bucket_name, dst_prefix = _split(dst)
    if src_bucket != dst_bucket_name:
        raise ValueError(f"cross-bucket copy refused: {src} -> {dst}")
    result = PairResult(src=src, dst=dst)
    src_objs = _listing(client, src_bucket, src_prefix)
    if not src_objs:
        raise FileNotFoundError(f"source is empty: {src}")
    result.src_objects = len(src_objs)
    result.src_bytes = sum(b.size for b in src_objs.values())
    existing = _listing(client, dst_bucket_name, dst_prefix)
    todo = [
        rel
        for rel, b in src_objs.items()
        if rel not in existing or (existing[rel].size, existing[rel].crc32c) != (b.size, b.crc32c)
    ]
    result.skipped = len(src_objs) - len(todo)
    dst_bucket = client.bucket(dst_bucket_name)
    with ThreadPoolExecutor(max_workers=REWRITE_WORKERS) as pool:
        list(pool.map(lambda rel: _copy_one(dst_bucket, src_objs[rel], dst_prefix + rel), todo))
    result.copied = len(todo)
    after = _listing(client, dst_bucket_name, dst_prefix)
    result.missing = sorted(set(src_objs) - set(after))
    result.mismatched = sorted(
        rel
        for rel in set(src_objs) & set(after)
        if (after[rel].size, after[rel].crc32c) != (src_objs[rel].size, src_objs[rel].crc32c)
    )
    return result


@click.command()
@click.option("--pairs", "pairs_url", required=True, help="gs:// TSV of src<TAB>dst prefixes")
@click.option("--log-dir", required=True, help="gs:// dir for per-pair results and summary.json")
def main(pairs_url: str, log_dir: str) -> None:
    log_dir = log_dir.rstrip("/")
    with fsspec.open(pairs_url, "r") as f:
        pairs = [tuple(line.rstrip("\n").split("\t")) for line in f if line.strip()]
    client = storage.Client()
    results = []
    for i, (src, dst) in enumerate(pairs):
        r = save_pair(client, src, dst)
        results.append(r)
        with fsspec.open(f"{log_dir}/pairs/{i:05d}.json", "w") as f:
            json.dump(asdict(r), f, indent=1)
        status = "OK" if not (r.missing or r.mismatched) else "BAD"
        print(
            f"[{i + 1}/{len(pairs)}] {status} {src} -> {dst}: {r.src_objects} objs {r.src_bytes / 1e9:.2f} GB "
            f"copied={r.copied} skipped={r.skipped} missing={len(r.missing)} mismatched={len(r.mismatched)}",
            file=sys.stderr,
        )
    bad = [r.src for r in results if r.missing or r.mismatched]
    summary = {
        "pairs": len(results),
        "objects": sum(r.src_objects for r in results),
        "bytes": sum(r.src_bytes for r in results),
        "bad": bad,
    }
    with fsspec.open(f"{log_dir}/summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary), file=sys.stderr)
    if bad:
        raise SystemExit(f"{len(bad)} pairs failed verification")


if __name__ == "__main__":
    main()
