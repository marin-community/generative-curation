# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Time Harrier forward passes per sequence bucket on one TPU host (synthetic tokens, no I/O).

Prints device throughput per bucket at the embed job's batch shapes, plus the device time a
representative shard's bucket mix would take, so it can be compared with the job's per-shard time.

    python -m experiments.datakit.embeddings.harrier.bench_lpv11 --tpu v4-8
"""

import argparse
import logging
import time

import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np
from fray.types import ResourceConfig
from haliax import Axis
from haliax.partitioning import set_mesh
from marin.processing.embeddings.harrier_jax import (
    BATCH_AXIS_NAME,
    DATA_AXIS_NAME,
    POSITION_AXIS_NAME,
    _compiled_embed_batch,
    load_harrier_jax,
)
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset

from experiments.datakit.embeddings.harrier.embed_lpv11 import _config

logger = logging.getLogger(__name__)

# Docs per bucket in 20k docs of an lpv11 shard (first 8,192 tokens), measured with the Harrier tokenizer.
SHARD_BUCKET_MIX = {128: 2115, 256: 2462, 512: 3835, 1024: 4250, 2048: 3509, 4096: 2035, 8192: 1794}
ITERATIONS = 8
PARAMS = 0.6e9


def _bench(_items, _shard):
    embedder = load_harrier_jax(_config())  # job defaults: 32 rows, 16,384 tokens per device
    config, mesh = embedder.config, embedder.mesh
    devices = len(mesh.devices.flat)
    results = {}
    with set_mesh(mesh):
        for seq in sorted(SHARD_BUCKET_MIX):
            per_device = min(config.batch_size_per_device, max(1, config.batch_token_limit_per_device // seq))
            rows = per_device * devices
            batch, position = Axis(BATCH_AXIS_NAME, rows), Axis(POSITION_AXIS_NAME, seq)
            ids = hax.shard_with_axis_mapping(
                hax.named(jnp.asarray(np.random.randint(1000, 50000, (rows, seq), dtype=np.int32)), (batch, position)),
                {BATCH_AXIS_NAME: DATA_AXIS_NAME},
                mesh=mesh,
            )
            lengths = hax.shard_with_axis_mapping(
                hax.named(jnp.full((rows,), seq, dtype=jnp.int32), (batch,)),
                {BATCH_AXIS_NAME: DATA_AXIS_NAME},
                mesh=mesh,
            )
            _compiled_embed_batch(embedder.model, ids, lengths).array.block_until_ready()
            start = time.time()
            for _ in range(ITERATIONS):
                out = _compiled_embed_batch(embedder.model, ids, lengths)
            out.array.block_until_ready()
            seconds = (time.time() - start) / ITERATIONS
            results[seq] = {"rows": rows, "seconds_per_batch": seconds, "tokens_per_s": rows * seq / seconds}
    peak = sum(d.num_cores if hasattr(d, "num_cores") else 1 for d in mesh.devices.flat)
    for seq, r in results.items():
        mfu = 2 * PARAMS * r["tokens_per_s"] / (devices * 275e12)
        logger.info(
            "bucket %5d: %4d rows, %.3fs/batch, %8.0f tok/s, ~%.0f%% of bf16 peak",
            seq,
            r["rows"],
            r["seconds_per_batch"],
            r["tokens_per_s"],
            100 * mfu,
        )
    docs = sum(SHARD_BUCKET_MIX.values())
    for cap in (8192, 4096, 2048, 1024, 512):
        mix: dict[int, int] = {}
        for seq, n in SHARD_BUCKET_MIX.items():
            mix[min(seq, cap)] = mix.get(min(seq, cap), 0) + n
        device_seconds = sum(n * seq / results[seq]["tokens_per_s"] for seq, n in mix.items())
        logger.info(
            "cap %5d tokens: %.1f device-seconds per 1k docs -> %.0f docs/s",
            cap,
            1000 * device_seconds / docs,
            docs / device_seconds,
        )
    logger.info("jax devices: %s (cores counted %d)", jax.devices()[:1], peak)
    yield {"ok": True}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tpu", required=True)
    a = ap.parse_args()
    ctx = ZephyrContext(
        name="harrier-bench",
        resources=ResourceConfig.with_tpu(a.tpu, cpu=8, ram="64g", disk="64g"),
        coordinator_resources=ResourceConfig(cpu=1, ram="8g", preemptible=False),
        max_workers=1,
    )
    ctx.execute(Dataset.from_list([0]).map_shard(_bench), verbose=True)


if __name__ == "__main__":
    main()
