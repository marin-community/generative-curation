# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Assemble the full (organic + synthetic) Nemotron repro grid corpus in us-central1 by server-side copies.

A ``GridCorpus`` is one flat directory, and the grid stages key their outputs by shard stem, so the full corpus
gets its own directory holding both the organic shards (``nemotron_repro_org_10k``) and the synthetic shards
(``export_grid_synth.py``), plus the organic shards' existing topic, quality and tokenize outputs copied under
the full dataset's names. The grid stages then skip every organic shard (done markers / existing parquet) and
only label and tokenize the synthetic ones. Copies are GCS ``rewrite`` calls (no client egress): within
us-central1 for the organic side, from us-west4 for the synthetic shards (an approved cross-region copy, ~55 GB).
A synthetic shard is copied only once its ``_done/<e>-<s>.json`` export marker exists, so a partially exported
shard is never picked up. Destination objects with the same size and crc32c are skipped, so a rerun copies only
new synthetic shards. Run on an Iris CPU worker in us-central1::

    python -m experiments.nemotron_repro.assemble_full_grid \\
        --synth gs://marin-us-west4/documents/nemotron_400m_1x_repro/grid_flat_synth
"""

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor

from google.api_core import exceptions as gcs_exceptions
from google.api_core.retry import Retry, if_exception_type
from google.cloud import storage

from experiments.baseline_collection.grid_corpora import GRID_CORPORA, Stage, stage_output_dir
from experiments.baseline_collection.grid_tokenize import tokenize_dir

logger = logging.getLogger(__name__)

ORGANIC = "nemotron_repro_org_10k"
FULL = "nemotron_repro_full_10k"
REWRITE_WORKERS = 32
SYNTH_PREFIX = "data-synth-"

_TRANSIENT = if_exception_type(
    gcs_exceptions.ServiceUnavailable,
    gcs_exceptions.InternalServerError,
    gcs_exceptions.BadGateway,
    gcs_exceptions.GatewayTimeout,
    gcs_exceptions.TooManyRequests,
)


def split(url: str) -> tuple[str, str]:
    bucket, _, prefix = url.removeprefix("gs://").partition("/")
    return bucket, prefix.rstrip("/") + "/"


def listing(client: storage.Client, url: str, recursive: bool) -> dict[str, storage.Blob]:
    """Blobs under ``url`` keyed by their name relative to it; top level only unless ``recursive``."""
    bucket, prefix = split(url)
    blobs = client.list_blobs(bucket, prefix=prefix, delimiter=None if recursive else "/")
    return {b.name[len(prefix) :]: b for b in blobs}


@Retry(predicate=_TRANSIENT, initial=2.0, maximum=60.0, multiplier=2.0, deadline=900.0)
def copy_blob(dst_bucket: storage.Bucket, src: storage.Blob, dst_name: str) -> None:
    token, _, _ = dst_bucket.blob(dst_name).rewrite(src)
    while token is not None:
        token, _, _ = dst_bucket.blob(dst_name).rewrite(src, token=token)


def sync(client: storage.Client, sources: dict[str, storage.Blob], dst: str) -> int:
    """Copy ``sources`` (relative name -> blob) under ``dst``, skipping identical objects; verify; return copies."""
    bucket_name, prefix = split(dst)
    existing = listing(client, dst, recursive=True)
    todo = [
        rel
        for rel, blob in sources.items()
        if rel not in existing or (existing[rel].size, existing[rel].crc32c) != (blob.size, blob.crc32c)
    ]
    bucket = client.bucket(bucket_name)
    with ThreadPoolExecutor(REWRITE_WORKERS) as pool:
        list(pool.map(lambda rel: copy_blob(bucket, sources[rel], prefix + rel), todo))
    after = listing(client, dst, recursive=True)
    bad = sorted(
        rel
        for rel, blob in sources.items()
        if rel not in after or (after[rel].size, after[rel].crc32c) != (blob.size, blob.crc32c)
    )
    if bad:
        raise RuntimeError(f"{len(bad)} objects missing or mismatched under {dst}, e.g. {bad[:3]}")
    logger.info(
        "%s: %d objects (%.2f GB), copied %d", dst, len(sources), sum(b.size for b in sources.values()) / 1e9, len(todo)
    )
    return len(todo)


def synthetic_sources(client: storage.Client, synth: str) -> dict[str, storage.Blob]:
    """The exported synthetic shards' parts and markers, for shards whose export marker exists."""
    blobs = listing(client, synth, recursive=True)
    done = {rel.removeprefix("_done/").removesuffix(".json") for rel in blobs if rel.startswith("_done/")}
    parts = {
        rel: b
        for rel, b in blobs.items()
        if rel.startswith(SYNTH_PREFIX) and rel.removeprefix(SYNTH_PREFIX).rsplit("-", 1)[0] in done
    }
    logger.info("%d synthetic shards exported, %d parts", len(done), len(parts))
    return parts | {f"_done/{name}.json": blobs[f"_done/{name}.json"] for name in done}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--synth", required=True, help="export_grid_synth.py output directory")
    args = parser.parse_args()

    client = storage.Client()
    full_dir = GRID_CORPORA[FULL].path
    organic_shards = {
        rel: b
        for rel, b in listing(client, GRID_CORPORA[ORGANIC].path, recursive=False).items()
        if rel.endswith(".jsonl.gz")
    }
    sync(client, organic_shards, full_dir)
    for src, dst in [
        (stage_output_dir(ORGANIC, Stage.TOPIC), stage_output_dir(FULL, Stage.TOPIC)),
        (stage_output_dir(ORGANIC, Stage.QUALITY), stage_output_dir(FULL, Stage.QUALITY)),
        (tokenize_dir(ORGANIC), tokenize_dir(FULL)),
    ]:
        sync(client, listing(client, src, recursive=True), dst)
    sync(client, synthetic_sources(client, args.synth), full_dir)
    logger.info("ASSEMBLE COMPLETE")


if __name__ == "__main__":
    main()
