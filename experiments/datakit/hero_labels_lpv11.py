# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Label the decontaminated lpv11 8M pool with the hero data's labels, one output file per source shard.

Each source shard ``data-*.jsonl.gz`` (``doc_id``, ``text``) and its Harrier embedding shard
(``record_id``, int8[1024], written by ``embeddings/harrier/embed_lpv11.py``) become
``{out}/{shard}.parquet``. The output has one row per document, in source order, with the three label
sets of ``hero_data.py``:

- ``cluster_5000``, ``dist_5000``, ``cluster_40``: the nearest of the 5,000 domain centroids
  (``DOMAIN_CLUSTER_ASSIGNMENT_PATH``) by squared L2 over the dequantized embedding, and its coarse
  bucket of 40. The distance is FAISS ``IndexFlatL2``'s ``|x|^2 + |c|^2 - 2 x.c``, as in
  ``cluster/domain/v0/assign.py``.
- ``content_type``, ``content_type_prob``, ``content_type_probs``: the ``domain_mlp_v1`` classifier over
  the L2-normalized embedding, as in the content-type step on ``mark/content-type-step``.
- ``raw_score``, ``score``, ``quality_bucket``: the ``nemotron88k_v1`` fusion scorer (``NEMOTRON_88K``)
  over a document's first 512 Nemotron ids and its embedding. The score is calibrated per content type
  and digitized at ``BUCKET_EDGES``, as in ``bucket.py``.

The hero run scored from stored Nemotron tokenize leaves. This pool has none, so workers tokenize with
the tokenize stage's own encoder (``text_preprocessor``). That encoder costs about a millisecond of
Python per document, so each task runs :data:`PREPARE_PROCESSES` CPU-only ``prepare-server`` processes
that read and tokenize shards beside the process that owns the TPU. Only a prefix of each text is
encoded: ``TEXT_CHAR_CAP`` characters, or ``FULL_TEXT_CHAR_CAP`` (the hero scorer's cap) when the shorter
prefix yields fewer than ``max_tokens + WINDOW_MARGIN_TOKENS`` ids. Both ways give the window the same
ids.

Device math runs at ``highest`` matmul precision. The fusion scorer casts its own matmuls to bfloat16,
as on the hero run's GPUs.

Every model is digest-checked against its pin before use. Outputs that already exist are skipped, so the
job can be resumed.

    python -m experiments.datakit.hero_labels_lpv11 run --out <prefix> --tpu v4-8 --limit-files 32
"""

import argparse
import concurrent.futures
import dataclasses
import functools
import gzip
import hashlib
import io
import itertools
import json
import logging
import os
import pickle
import queue
import subprocess
import sys
import tempfile
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from fray.types import ResourceConfig
from levanter.data.text.formats import TextLmDatasetFormat
from levanter.tokenizers import TokenizerBackend, load_tokenizer
from marin.processing.tokenize._core import IdPreservingPreprocessor, text_preprocessor
from rigging.filesystem.cluster_config import marin_prefix
from rigging.filesystem.storage_path import StoragePath, prefix_join
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset, ShardInfo
from zephyr.runners import InlineRunner

from experiments.datakit.cluster.quality.fast_transformer import domain_mlp
from experiments.datakit.cluster.quality.fast_transformer.artifact import BUCKET_EDGES
from experiments.datakit.cluster.quality.fast_transformer.calibrate import Calibration, load_calibration
from experiments.datakit.cluster.quality.fast_transformer.inference import data_parallel_shardings, predict
from experiments.datakit.cluster.quality.fast_transformer.quality_model import require_pinned_calibration
from experiments.datakit.cluster.quality.fast_transformer.score_fusion import (
    BATCH_DOCS,
    normalize_embeddings,
    pad_ids,
    pinned_scorer,
)
from experiments.datakit.cluster.quality.fast_transformer.scorer import PooledScorer
from experiments.datakit.embeddings.harrier.pipeline import QUANT_SCALE
from experiments.datakit.hero_data import DOMAIN_CLUSTER_ASSIGNMENT_PATH, NEMOTRON_88K

logger = logging.getLogger(__name__)

SOURCE = (
    "gs://marin-us-central2/documents/baseline_lpv11_fastpipe_v2_1_fused_deduped/8582115warcs/"
    "deduped_c075_decon-full-val-pooldf1000-codedf100"
)
EMBEDDINGS = f"{SOURCE}_harrier_int8"
EMBEDDING_DIM = 1024

# The domain clustering behind DOMAIN_CLUSTER_ASSIGNMENT_PATH, with the digests published beside its
# copy on Hugging Face (marin-community/marin-data-mix-tools, 08.18.2026/manifest.json).
K_TRAIN = 5000
K_COARSE = 40
CENTROIDS_FILE = f"centroids_{K_TRAIN}.npy"
CENTROIDS_SHA256 = "8fff2eecc05c48835c3e91d9de2d6205ccc89a0d52afec5e5cba04dc3671ef79"
LOOKUP_FILE = f"lookup_{K_TRAIN}_to_{K_COARSE}.npy"
LOOKUP_SHA256 = "6c1f7d1528b3529415569e0e5ffac4b5da9db8d68c1eaaa28d07c1f3f935b9f0"

# hero_data.DOMAIN_MLP_V1 on mark/content-type-step: the content-type classifier the per-type
# calibration in NEMOTRON_88K routes through.
DOMAIN_MLP_PATH = "datakit/models/content_type/domain_mlp_v1/domain_mlp.npz"
DOMAIN_MLP_SHA256 = "e9221ce6156928fbc967a3368be6ad9b58e6804fb99860dcfe2038ccf833c0df"
DOMAIN_MLP_LABELS = ("prose", "code", "math", "multilingual", "structured", "agentic", "other")

TEXT_FORMAT = TextLmDatasetFormat()
# 8 characters a token over the 512-token window; a document whose prefix holds fewer ids than the
# window plus a margin is encoded again from FULL_TEXT_CHAR_CAP characters.
TEXT_CHAR_CAP = 4_096
# The hero scorer's cap (score_fusion.TEXT_CHAR_CAP on mark/content-type-step).
FULL_TEXT_CHAR_CAP = 65_536
# Ids past the window an encoded prefix must hold, so its cut cannot change a window id.
WINDOW_MARGIN_TOKENS = 64
# Documents encoded at once, which bounds a prepare process's Python id lists.
ENCODE_CHUNK_DOCS = 4_096

# Source shards per Zephyr task, and the task's TPU worker.
GROUP_SHARDS = 64
WORKER_CPUS = 128
WORKER_RAM = "192g"
# A task's prepare processes, the tokenizer threads in each, and the prepared shards it holds beyond
# those being prepared, so a process that frees up has its next shard queued.
PREPARE_PROCESSES = 24
PREPARE_TOKENIZER_THREADS = 4
PREPARE_QUEUE_EXTRA = 2
# The summary written beside the labels, and the file reads it keeps in flight.
SUMMARY_FILE = "_summary.json"
SUMMARY_THREADS = 64
SCORE_HISTOGRAM_BINS = 100
# Where ``python -m experiments...`` resolves, for the prepare processes.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SCHEMA = pa.schema(
    [
        pa.field("record_id", pa.string()),
        pa.field(f"cluster_{K_TRAIN}", pa.int32()),
        pa.field(f"dist_{K_TRAIN}", pa.float32()),
        pa.field(f"cluster_{K_COARSE}", pa.int32()),
        pa.field("content_type", pa.string()),
        pa.field("content_type_prob", pa.float32()),
        pa.field("content_type_probs", pa.list_(pa.float32(), len(DOMAIN_MLP_LABELS))),
        pa.field("raw_score", pa.float32()),
        pa.field("score", pa.float32()),
        pa.field("quality_bucket", pa.int32()),
    ]
)


@dataclass(frozen=True)
class ModelUris:
    """Where a worker reads the three models; resolved once by the launcher."""

    cluster_dir: str
    domain_mlp: str
    quality_dir: str


@dataclass(frozen=True)
class Models:
    centroids: jax.Array
    centroid_sq_norms: jax.Array
    coarse_lookup: np.ndarray
    content_type: domain_mlp.DomainMlp
    scorer: PooledScorer
    """The fusion scorer, its weights replicated on every chip that ``predict`` shards a batch over."""
    calibration: Calibration


@dataclass(frozen=True)
class PreparedShard:
    """One source shard, read and tokenized: everything the device step needs."""

    source: str
    record_ids: pa.Array
    embeddings: np.ndarray
    tokens: np.ndarray
    full_text_docs: int
    seconds: float


def model_uris(prefix: str) -> ModelUris:
    return ModelUris(
        cluster_dir=prefix_join(prefix, DOMAIN_CLUSTER_ASSIGNMENT_PATH),
        domain_mlp=prefix_join(prefix, DOMAIN_MLP_PATH),
        quality_dir=prefix_join(prefix, NEMOTRON_88K.model_path),
    )


def _pinned_bytes(uri: str, sha256: str) -> bytes:
    with StoragePath(uri).open("rb") as fh:
        data = fh.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise ValueError(f"{uri} digests to {digest}, but the pin is {sha256}")
    return data


@functools.cache
def load_models(uris: ModelUris) -> Models:
    """The process's models, digest-checked and loaded once; a task calls this from its main thread."""
    centroids = np.load(io.BytesIO(_pinned_bytes(f"{uris.cluster_dir}/{CENTROIDS_FILE}", CENTROIDS_SHA256)))
    lookup = np.load(io.BytesIO(_pinned_bytes(f"{uris.cluster_dir}/{LOOKUP_FILE}", LOOKUP_SHA256)))
    if centroids.shape != (K_TRAIN, EMBEDDING_DIM) or lookup.shape != (K_TRAIN,):
        raise ValueError(f"centroids {centroids.shape} and lookup {lookup.shape} do not match K={K_TRAIN}")
    centroids = centroids.astype(np.float32, copy=False)

    _pinned_bytes(uris.domain_mlp, DOMAIN_MLP_SHA256)
    mlp, labels = domain_mlp.load(uris.domain_mlp)
    if labels != DOMAIN_MLP_LABELS:
        raise ValueError(f"{uris.domain_mlp} emits {labels}, but domain_mlp_v1 pins {DOMAIN_MLP_LABELS}")

    scorer = pinned_scorer(uris.quality_dir, NEMOTRON_88K)
    # Placed once: weights left on one chip would be copied to the others on every batch.
    weights, rest = eqx.partition(scorer.model, eqx.is_array)
    _, replicated, _ = data_parallel_shardings()
    scorer = dataclasses.replace(scorer, model=eqx.combine(jax.device_put(weights, replicated), rest))
    require_pinned_calibration(NEMOTRON_88K, uris.quality_dir)
    calibration = load_calibration(uris.quality_dir)
    return Models(
        centroids=jnp.asarray(centroids),
        centroid_sq_norms=jnp.asarray((centroids.astype(np.float64) ** 2).sum(axis=1).astype(np.float32)),
        coarse_lookup=lookup.astype(np.int32, copy=False),
        content_type=mlp,
        scorer=scorer,
        calibration=calibration,
    )


@functools.cache
def nemotron_encoder() -> IdPreservingPreprocessor:
    """The tokenize stage's encoder under the scorer's pinned tokenizer, loaded once per process."""
    return IdPreservingPreprocessor(
        text_preprocessor(TEXT_FORMAT, load_tokenizer(NEMOTRON_88K.tokenizer, backend=TokenizerBackend.HF))
    )


def _encode(encoder: IdPreservingPreprocessor, texts: list[str]) -> list[list[int]]:
    rows = encoder([{"id": str(i), "text": text} for i, text in enumerate(texts)])
    ids = [row[TEXT_FORMAT.token_data_key] for row in rows]
    empty = sum(len(row) == 0 for row in ids)
    if empty:
        raise ValueError(f"{empty} of {len(texts)} documents encoded to no tokens")
    return ids


def window_ids(encoder: IdPreservingPreprocessor, texts: pa.Array, max_tokens: int) -> tuple[list[list[int]], int]:
    """Each document's encoded prefix, long enough that its first ``max_tokens`` ids are exact.

    Returns the id rows and how many documents needed the ``FULL_TEXT_CHAR_CAP`` prefix.
    """
    capped = pc.utf8_slice_codeunits(texts, 0, TEXT_CHAR_CAP).to_pylist()
    rows = _encode(encoder, capped)
    lengths = pc.utf8_length(texts).to_numpy(zero_copy_only=False)
    short = [
        i for i, row in enumerate(rows) if len(row) < max_tokens + WINDOW_MARGIN_TOKENS and lengths[i] > TEXT_CHAR_CAP
    ]
    if short:
        full = pc.utf8_slice_codeunits(texts.take(pa.array(short)), 0, FULL_TEXT_CHAR_CAP).to_pylist()
        for i, row in zip(short, _encode(encoder, full), strict=True):
            rows[i] = row
    return rows, len(short)


def _read_documents(path: str) -> tuple[pa.Array, pa.Array]:
    ids, texts = [], []
    with StoragePath(path).open("rb") as raw, gzip.open(raw, "rt", encoding="utf-8") as fh:
        for line in fh:
            record = json.loads(line)
            ids.append(record["doc_id"])
            texts.append(record["text"])
    return pa.array(ids, pa.string()), pa.array(texts, pa.large_string())


def _read_embeddings(path: str) -> tuple[pa.Array, np.ndarray]:
    with StoragePath(path).open("rb") as fh:
        table = pq.read_table(fh, columns=["record_id", "embedding"])
    embeddings = table.column("embedding").combine_chunks().flatten().to_numpy(zero_copy_only=False)
    return table.column("record_id").combine_chunks(), embeddings.reshape(table.num_rows, EMBEDDING_DIM)


def embedding_path(embeddings_dir: str, source: str) -> str:
    return f"{embeddings_dir}/{os.path.basename(source).removesuffix('.jsonl.gz')}.parquet"


def output_path(out: str, source: str) -> str:
    return f"{out}/{os.path.basename(source).removesuffix('.jsonl.gz')}.parquet"


def prepare_shard(source: str, embeddings_dir: str, max_tokens: int, remap_table: np.ndarray) -> PreparedShard:
    """Read one source shard with its embedding shard and tokenize its documents into scorer windows."""
    start = time.time()
    doc_ids, texts = _read_documents(source)
    record_ids, embeddings = _read_embeddings(embedding_path(embeddings_dir, source))
    if not record_ids.equals(doc_ids.cast(record_ids.type)):
        raise ValueError(f"{source}: the embedding shard's record_ids are not the source's doc_ids in order")
    encoder = nemotron_encoder()
    tokens = np.empty((len(texts), max_tokens), np.int32)
    full_text_docs = 0
    for begin in range(0, len(texts), ENCODE_CHUNK_DOCS):
        rows, full = window_ids(encoder, texts.slice(begin, ENCODE_CHUNK_DOCS), max_tokens)
        tokens[begin : begin + len(rows)] = pad_ids(rows, max_tokens, remap_table)
        full_text_docs += full
    return PreparedShard(source, record_ids, embeddings, tokens, full_text_docs, time.time() - start)


def serve_prepare(embeddings_dir: str, max_tokens: int, remap_table_path: str) -> None:
    """A prepare process: for each ``<source>\\t<result path>`` line on stdin, pickle the prepared shard to
    the result path and reply with that path on stdout. Ends when stdin closes."""
    replies = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    # Keep the reply pipe to the protocol: anything else written to stdout goes to the log on stderr.
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    remap_table = np.load(remap_table_path)
    for line in sys.stdin:
        source, result_path = line.rstrip("\n").split("\t")
        prepared = prepare_shard(source, embeddings_dir, max_tokens, remap_table)
        partial = f"{result_path}.partial"
        with open(partial, "wb") as fh:
            pickle.dump(prepared, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(partial, result_path)
        replies.write(f"{result_path}\n")


class PreparePool:
    """A task's CPU-only ``prepare-server`` processes, started with ``python -m`` like Zephyr's own
    subprocess runner. Multiprocessing's ``spawn`` and ``forkserver`` would re-run the worker's entry
    script in each child, and ``fork`` would copy a process holding the TPU runtime's threads.

    :meth:`prepare` is called from many threads at once; each call takes an idle process. A process that
    dies fails the shard it held, and closing the pool wakes callers still waiting for a process.
    """

    def __init__(self, embeddings_dir: str, max_tokens: int, remap_table: np.ndarray, processes: int):
        self._scratch = tempfile.TemporaryDirectory(prefix="hero-labels-")
        remap_path = os.path.join(self._scratch.name, "remap_table.npy")
        np.save(remap_path, remap_table)
        command = [
            *(sys.executable, "-u", "-m", __name__, "prepare-server"),
            *("--embeddings", embeddings_dir, "--max-tokens", str(max_tokens), "--remap-table", remap_path),
        ]
        env = {
            **os.environ,
            "JAX_PLATFORMS": "cpu",
            "TOKENIZERS_PARALLELISM": "true",
            "RAYON_RS_NUM_CPUS": str(PREPARE_TOKENIZER_THREADS),
        }
        self._children = [
            subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env, cwd=REPO_ROOT)
            for _ in range(processes)
        ]
        self._idle: queue.SimpleQueue[subprocess.Popen | None] = queue.SimpleQueue()
        for child in self._children:
            self._idle.put(child)
        self._results = itertools.count()

    def prepare(self, source: str) -> PreparedShard:
        child = self._idle.get()
        if child is None:
            raise RuntimeError(f"the prepare pool closed before {source} was prepared")
        result_path = os.path.join(self._scratch.name, f"{next(self._results)}.pkl")
        child.stdin.write(f"{source}\t{result_path}\n")
        child.stdin.flush()
        reply = child.stdout.readline().rstrip("\n")
        if reply != result_path:
            raise RuntimeError(f"prepare process {child.pid} exited ({child.poll()}) while preparing {source}")
        self._idle.put(child)
        with open(result_path, "rb") as fh:
            prepared = pickle.load(fh)
        os.remove(result_path)
        return prepared

    def __enter__(self) -> "PreparePool":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for child in self._children:
            if exc_type is None:
                child.stdin.close()
            else:
                child.kill()
        for child in self._children:
            child.wait()
            self._idle.put(None)
        self._scratch.cleanup()


@jax.jit
def _nearest_centroid(x: jax.Array, centroids: jax.Array, centroid_sq_norms: jax.Array):
    inner = jnp.matmul(x, centroids.T, precision=jax.lax.Precision.HIGHEST)
    distances = jnp.sum(x * x, axis=1, keepdims=True) + centroid_sq_norms[None, :] - 2 * inner
    nearest = jnp.argmin(distances, axis=1)
    return nearest.astype(jnp.int32), jnp.maximum(jnp.take_along_axis(distances, nearest[:, None], axis=1)[:, 0], 0)


def nearest_centroids(models: Models, embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest centroid and its squared L2 distance per int8 row, at a fixed batch shape."""
    clusters, distances = [], []
    for start in range(0, len(embeddings), BATCH_DOCS):
        chunk = embeddings[start : start + BATCH_DOCS]
        x = np.zeros((BATCH_DOCS, EMBEDDING_DIM), np.float32)
        x[: len(chunk)] = chunk.astype(np.float32) * QUANT_SCALE
        nearest, distance = _nearest_centroid(jnp.asarray(x), models.centroids, models.centroid_sq_norms)
        clusters.append(np.asarray(nearest)[: len(chunk)])
        distances.append(np.asarray(distance)[: len(chunk)])
    return np.concatenate(clusters), np.concatenate(distances)


def content_type_probabilities(model: domain_mlp.DomainMlp, normalized: np.ndarray) -> np.ndarray:
    """``domain_mlp.predict_probabilities`` at whole batches only, so its op-by-op forward never compiles
    for a new tail shape; rows do not interact, so padding rows change nothing."""
    rows = -(-len(normalized) // domain_mlp.PREDICT_BATCH) * domain_mlp.PREDICT_BATCH
    padded = np.zeros((rows, normalized.shape[1]), np.float32)
    padded[: len(normalized)] = normalized
    return domain_mlp.predict_probabilities(model, padded)[: len(normalized)]


def label_shard(models: Models, shard: PreparedShard) -> tuple[pa.Table, dict[str, float]]:
    """The label rows of one prepared shard, in source order, and the seconds each step took."""
    seconds: dict[str, float] = {}
    start = time.time()
    with jax.default_matmul_precision("highest"):
        cluster, distance = nearest_centroids(models, shard.embeddings)
        seconds["clusters"] = time.time() - start
        normalized = normalize_embeddings(shard.embeddings)
        probabilities = content_type_probabilities(models.content_type, normalized)
        seconds["types"] = time.time() - start - sum(seconds.values())
        raw = predict(models.scorer.model, shard.tokens, batch_size=BATCH_DOCS, doc_embed=normalized)
        seconds["scores"] = time.time() - start - sum(seconds.values())
    raw = raw.astype(np.float32)
    best = probabilities.argmax(axis=1)
    content_type = np.asarray(DOMAIN_MLP_LABELS)[best]
    score = models.calibration.apply(raw, content_type).astype(np.float32)
    table = pa.table(
        [
            shard.record_ids.cast(pa.string()),
            pa.array(cluster, pa.int32()),
            pa.array(distance.astype(np.float32), pa.float32()),
            pa.array(models.coarse_lookup[cluster], pa.int32()),
            pa.array(content_type, pa.string()),
            pa.array(probabilities[np.arange(len(best)), best], pa.float32()),
            pa.FixedSizeListArray.from_arrays(pa.array(probabilities.ravel(), pa.float32()), len(DOMAIN_MLP_LABELS)),
            pa.array(raw, pa.float32()),
            pa.array(score, pa.float32()),
            pa.array(np.digitize(score, BUCKET_EDGES).astype(np.int32), pa.int32()),
        ],
        schema=SCHEMA,
    )
    seconds["table"] = time.time() - start - sum(seconds.values())
    return table, seconds


def _write_labels(table: pa.Table, path: str) -> None:
    with StoragePath(path).open("wb") as fh:
        pq.write_table(table, fh, compression="zstd")


def label_group(models: Models, pool: PreparePool, sources: list[str], out: str) -> Iterator[dict]:
    """Label ``sources`` in order: prepare processes read and tokenize ahead while the device labels."""
    todo = deque(sources)
    prepared: deque[concurrent.futures.Future] = deque()
    written: deque[tuple[concurrent.futures.Future, dict]] = deque()
    preparing = concurrent.futures.ThreadPoolExecutor(PREPARE_PROCESSES)
    try:
        with concurrent.futures.ThreadPoolExecutor(1) as writer:
            while todo or prepared:
                while todo and len(prepared) < PREPARE_PROCESSES + PREPARE_QUEUE_EXTRA:
                    prepared.append(preparing.submit(pool.prepare, todo.popleft()))
                ready = prepared.popleft().result()
                table, seconds = label_shard(models, ready)
                name = os.path.basename(ready.source)
                logger.info(
                    "labeled %s: %d docs (%d full-text), prepare %.1fs, label %.1fs (%s)",
                    name,
                    table.num_rows,
                    ready.full_text_docs,
                    ready.seconds,
                    sum(seconds.values()),
                    ", ".join(f"{step} {value:.1f}s" for step, value in seconds.items()),
                )
                summary = {"file": name, "docs": table.num_rows, "full_text_docs": ready.full_text_docs}
                written.append((writer.submit(_write_labels, table, output_path(out, ready.source)), summary))
                while written and written[0][0].done():
                    future, summary = written.popleft()
                    future.result()
                    yield summary
            for future, summary in written:
                future.result()
                yield summary
    finally:
        preparing.shutdown(wait=False, cancel_futures=True)


def _label_groups(out: str, embeddings_dir: str, uris: ModelUris):
    def run(groups: Iterator[list[str]], shard: ShardInfo) -> Iterator[dict]:
        models = load_models(uris)
        for group in groups:
            # A retried task skips the shards its earlier attempt finished.
            sources = [s for s in group if not StoragePath(output_path(out, s)).exists()]
            if not sources:
                continue
            with PreparePool(
                embeddings_dir, models.scorer.max_tokens, models.scorer.remap_table, PREPARE_PROCESSES
            ) as pool:
                yield from label_group(models, pool, sources, out)

    return run


def launch(a: argparse.Namespace) -> None:
    prefix = marin_prefix()
    if not a.source.startswith(f"{prefix}/") or not a.out.startswith(f"{prefix}/"):
        raise ValueError(f"source {a.source} and output {a.out} must sit under this region's prefix {prefix}")
    uris = model_uris(prefix)
    files = sorted(str(m) for m in StoragePath(f"{a.source}/data-*.jsonl.gz").glob())[: a.limit_files]
    done = {str(m) for m in StoragePath(f"{a.out}/*.parquet").glob()}
    todo = [f for f in files if output_path(a.out, f) not in done]
    logger.info("%d of %d shards left; models %s", len(todo), len(files), uris)
    if not todo:
        return
    groups = [todo[i : i + GROUP_SHARDS] for i in range(0, len(todo), GROUP_SHARDS)]
    ctx = ZephyrContext(
        name="hero-labels-lpv11",
        resources=ResourceConfig.with_tpu(a.tpu, cpu=a.worker_cpus, ram=WORKER_RAM, disk="64g"),
        coordinator_resources=ResourceConfig(cpu=2, ram="16g", preemptible=False),
        max_workers=min(a.max_workers, len(groups)),
        stage_runner_factory=InlineRunner,
    )
    ctx.execute(Dataset.from_list(groups).map_shard(_label_groups(a.out, a.embeddings, uris)), verbose=True)


@dataclass
class LabelCounts:
    """Label counts over some output files."""

    files: int
    rows: int
    cluster_5000: np.ndarray
    """Documents per fine cluster, ``[K_TRAIN]``."""
    joint: np.ndarray
    """Documents per (coarse cluster, content type, quality bucket), ``[K_COARSE, types, buckets]``."""
    score_histogram: np.ndarray
    """Calibrated scores in ``SCORE_HISTOGRAM_BINS`` equal bins over [0, 1]."""

    def __add__(self, other: "LabelCounts") -> "LabelCounts":
        return LabelCounts(
            self.files + other.files,
            self.rows + other.rows,
            self.cluster_5000 + other.cluster_5000,
            self.joint + other.joint,
            self.score_histogram + other.score_histogram,
        )


def label_counts(path: str) -> LabelCounts:
    with StoragePath(path).open("rb") as fh:
        table = pq.read_table(fh, columns=["cluster_5000", "cluster_40", "content_type", "quality_bucket", "score"])
    types = pc.index_in(table.column("content_type"), value_set=pa.array(DOMAIN_MLP_LABELS))
    if types.null_count:
        raise ValueError(f"{path}: content types outside {DOMAIN_MLP_LABELS}")
    buckets = len(BUCKET_EDGES) + 1
    cell = (table.column("cluster_40").to_numpy() * len(DOMAIN_MLP_LABELS) + types.to_numpy()) * buckets
    cell = cell + table.column("quality_bucket").to_numpy()
    histogram, _ = np.histogram(table.column("score").to_numpy(), bins=SCORE_HISTOGRAM_BINS, range=(0.0, 1.0))
    return LabelCounts(
        files=1,
        rows=table.num_rows,
        cluster_5000=np.bincount(table.column("cluster_5000").to_numpy(), minlength=K_TRAIN),
        joint=np.bincount(cell, minlength=K_COARSE * len(DOMAIN_MLP_LABELS) * buckets).reshape(
            K_COARSE, len(DOMAIN_MLP_LABELS), buckets
        ),
        score_histogram=histogram,
    )


def summarize(a: argparse.Namespace) -> None:
    """Count the labels over every output file and write them, with the model pins, to ``SUMMARY_FILE``."""
    sources = sorted(str(m) for m in StoragePath(f"{a.source}/data-*.jsonl.gz").glob())
    outputs = sorted(str(m) for m in StoragePath(f"{a.out}/*.parquet").glob())
    expected = sorted(output_path(a.out, f) for f in sources)
    if outputs != expected:
        raise ValueError(f"{len(outputs)} outputs for {len(sources)} source shards; the run is not complete")
    total = None
    with concurrent.futures.ThreadPoolExecutor(SUMMARY_THREADS) as pool:
        for counts in pool.map(label_counts, outputs):
            total = counts if total is None else total + counts
            if total.files % 10_000 == 0:
                logger.info("counted %d of %d files, %d rows", total.files, len(outputs), total.rows)
    summary = {
        "source": a.source,
        "embeddings": a.embeddings,
        "files": total.files,
        "rows": total.rows,
        "pins": {
            "domain_clusters": DOMAIN_CLUSTER_ASSIGNMENT_PATH,
            "centroids_sha256": CENTROIDS_SHA256,
            "lookup_sha256": LOOKUP_SHA256,
            "content_type": DOMAIN_MLP_PATH,
            "content_type_sha256": DOMAIN_MLP_SHA256,
            "quality": dataclasses.asdict(NEMOTRON_88K),
        },
        "content_types": list(DOMAIN_MLP_LABELS),
        "bucket_edges": list(BUCKET_EDGES),
        "cluster_5000_docs": total.cluster_5000.tolist(),
        "cluster_40_type_bucket_docs": total.joint.tolist(),
        "score_histogram": total.score_histogram.tolist(),
    }
    with StoragePath(f"{a.out}/{SUMMARY_FILE}").open("w") as fh:
        json.dump(summary, fh)
    logger.info("%d files, %d rows; wrote %s/%s", total.files, total.rows, a.out, SUMMARY_FILE)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = ap.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Label the pool on TPU workers.")
    run.add_argument("--source", default=SOURCE)
    run.add_argument("--embeddings", default=EMBEDDINGS)
    run.add_argument("--out", required=True)
    run.add_argument("--tpu", required=True, help="TPU variant per worker, e.g. v4-8.")
    run.add_argument("--worker-cpus", type=int, default=WORKER_CPUS)
    run.add_argument("--max-workers", type=int, default=1)
    run.add_argument("--limit-files", type=int, help="Label only the first N source shards (pilots).")
    summary = commands.add_parser("summarize", help=f"Count the finished labels into {SUMMARY_FILE}.")
    summary.add_argument("--source", default=SOURCE)
    summary.add_argument("--embeddings", default=EMBEDDINGS)
    summary.add_argument("--out", required=True)
    server = commands.add_parser("prepare-server", help="A task's CPU-only prepare process (internal).")
    server.add_argument("--embeddings", required=True)
    server.add_argument("--max-tokens", type=int, required=True)
    server.add_argument("--remap-table", required=True)
    a = ap.parse_args()
    if a.command == "prepare-server":
        serve_prepare(a.embeddings, a.max_tokens, a.remap_table)
        return
    if a.command == "summarize":
        summarize(a)
        return
    launch(a)


if __name__ == "__main__":
    # Zephyr pickles the map function. Run it from the importable module rather than __main__ so workers
    # resolve its functions by reference and keep the per-process model cache across tasks.
    from experiments.datakit import hero_labels_lpv11

    hero_labels_lpv11.main()
