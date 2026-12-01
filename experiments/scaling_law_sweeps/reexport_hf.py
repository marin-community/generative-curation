# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Re-export the HF checkpoints of finished curation-sweep cells from their Levanter checkpoints.

Every HF export written between the 2026-10-29 upstream merge and the ``hf_export`` gather fix held one
device's slice of each model-sharded tensor (a 4-chip run's embedding axis came out a quarter wide), so
``run_olmo_bpb_eval`` fails to load them. The Levanter checkpoints under ``{output_path}/checkpoints`` are
intact. This rebuilds the model from the cell's result JSON (``plan`` carries the Qwen3 config primitives,
``method.tokenizer`` the tokenizer, ``run.output_path`` the checkpoint root), loads the latest checkpoint
on the host CPU, writes ``{output_path}/hf/{step}`` again in float32 (what the trainer wrote), and verifies
the safetensors header before marking the cell ``_reexported_ok``.

``--swarm CORPUS`` does the same for OLMix swarm mixtures: their result JSONs
(``metadata/olmix_swarm_results/<corpus>/``) carry ``hidden_dim``, ``seq_len``, ``output_path`` and the
manifest (tokenizer); layers, heads and MLP width are the proxy constants every mixture trains with.

Run in the region holding the checkpoints; a 1B-parameter cell needs ~5 GB of host RAM in float32::

    uv run iris --config lib/iris/config/marin.yaml job run --no-wait --region us-east5 --cpu 8 --memory 14GB \\
        --enable-extra-resources --no-preemptible --priority interactive --job-name reexport-atlantic-small \\
        -e HF_TOKEN "$HF_TOKEN" -- python -m experiments.scaling_law_sweeps.reexport_hf \\
        --method atlantic_cc_10k --max-hidden 1536
"""

from __future__ import annotations

import argparse
import json
import logging
import posixpath
import struct
from contextlib import ExitStack, contextmanager

import equinox as eqx
import fsspec
import haliax.partitioning
import jax
from haliax import Axis
from haliax.partitioning import ResourceAxis
from jax.sharding import AxisType
from levanter.checkpoint import latest_checkpoint_path, load_checkpoint
from levanter.compat.hf_checkpoints import load_tokenizer
from levanter.layers.rotary import Llama3RotaryEmbeddingsConfig
from levanter.models.qwen import Qwen3Config
from levanter.utils.jax_utils import is_inexact_arrayish, local_cpu_mesh
from levanter.utils.mesh import create_mesh_from_axis_specs

from experiments.data_mixing.run_olmix_swarm_standalone import (
    PROXY_HIDDEN_DIM,
    PROXY_INTERMEDIATE_DIM,
    PROXY_NUM_HEADS,
    PROXY_NUM_LAYERS,
)
from experiments.scaling_law_sweeps.olmo_bpb.build_curation_bpb_manifest import RESULTS_PREFIX

logger = logging.getLogger(__name__)

OK_MARKER = "_reexported_ok"
# Small shards keep the exporter's 2x-per-shard host reservation under the 14 GB CPU pool for ~1B models.
MAX_SHARD_BYTES = 1_000_000_000
EMBED_KEY = "model.embed_tokens.weight"
SAFETENSORS_INDEX = "model.safetensors.index.json"


@contextmanager
def accelerator_mesh(axis_type: AxisType):
    """Replicated mesh over every local accelerator.

    Levanter's checkpoint loader needs an active mesh. TPU hosts whose JAX build has no CPU
    backend (``JAX_PLATFORMS=tpu``) cannot use ``local_cpu_mesh``, so they load onto the
    accelerators instead.
    """
    devices = jax.devices()
    mesh = create_mesh_from_axis_specs(
        ici_axes={
            ResourceAxis.REPLICA: 1,
            ResourceAxis.DATA: len(devices),
            ResourceAxis.MODEL: 1,
            ResourceAxis.CONTEXT: 1,
        },
        dcn_axes={},
        devices=devices,
        axis_types=(axis_type,) * 4,
    )
    with haliax.partitioning.set_mesh(mesh):
        yield mesh


STALE_SUFFIX = ".stale_quarterwidth"


def _fs():
    return fsspec.filesystem("gcs")


def result_paths(method: str, results_prefix: str) -> list[str]:
    fs = _fs()
    prefix = f"{results_prefix.rstrip('/')}/curation-{method}-"
    return sorted(f"gs://{p}" for p in fs.glob(prefix + "*.json") if ".bak" not in p)


def swarm_result_paths(corpus: str, region: str) -> list[str]:
    fs = _fs()
    prefix = f"gs://marin-{region}/metadata/olmix_swarm_results/{corpus}/"
    return sorted(f"gs://{p}" for p in fs.glob(prefix + "*.json"))


def load_cell(result_path: str) -> tuple[dict, str, str]:
    """``(plan, tokenizer, output_path)`` for a natural-sweep cell or a swarm mixture result."""
    with fsspec.open(result_path, "r") as f:
        result = json.load(f)
    if "plan" in result:
        return result["plan"], result["method"]["tokenizer"], result["run"]["output_path"]
    with fsspec.open(result["manifest"], "r") as f:
        tokenizer = json.load(f)["tokenizer"]
    plan = {
        "run_name": result["run_name"],
        "hidden_dim": result["hidden_dim"],
        "num_layers": PROXY_NUM_LAYERS,
        "num_heads": PROXY_NUM_HEADS,
        "intermediate_dim": PROXY_INTERMEDIATE_DIM,
        "seq_len": result["seq_len"],
    }
    if plan["hidden_dim"] != PROXY_HIDDEN_DIM:
        raise ValueError(f"{result['run_name']}: hidden_dim {plan['hidden_dim']} is not the proxy's {PROXY_HIDDEN_DIM}")
    return plan, tokenizer, result["output_path"]


def model_config_from_plan(plan: dict) -> Qwen3Config:
    """The exact config the sweep child trained with (mirrors run_curation_train_standalone)."""
    return Qwen3Config(
        hidden_dim=plan["hidden_dim"],
        intermediate_dim=plan["intermediate_dim"],
        num_layers=plan["num_layers"],
        num_heads=plan["num_heads"],
        num_kv_heads=plan["num_heads"],
        max_seq_len=plan["seq_len"],
        rope=Llama3RotaryEmbeddingsConfig(),
    )


def safetensors_shapes(path: str) -> dict[str, list[int]]:
    with fsspec.open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    return {k: v["shape"] for k, v in header.items() if k != "__metadata__"}


def retire_stale_weights(hf_dir: str) -> None:
    """Rename weight files the fresh export did not write, so no loader picks up the broken one.

    A quarter-width model that fit in one ``model.safetensors`` re-exports as several shards plus
    an index; the old single file stays behind and HF ``from_pretrained`` prefers it over the index.
    """
    fs = _fs()
    index_path = f"{hf_dir.rstrip('/')}/{SAFETENSORS_INDEX}"
    if not fs.exists(index_path):
        return
    with fsspec.open(index_path, "r") as f:
        current = set(json.load(f)["weight_map"].values())
    for path in fs.glob(f"{hf_dir.rstrip('/')}/*.safetensors"):
        name = posixpath.basename(path)
        if name not in current:
            fs.mv(path, f"{path}{STALE_SUFFIX}")
            logger.info("retired stale %s -> %s%s", name, name, STALE_SUFFIX)


def index_shards(hf_dir: str) -> list[str]:
    """The safetensors files the export's index references (or the single unsharded file)."""
    fs = _fs()
    index = f"{hf_dir}/model.safetensors.index.json"
    if not fs.exists(index):
        return [f"{hf_dir}/model.safetensors"]
    with fsspec.open(index, "r") as f:
        weight_map = json.load(f)["weight_map"]
    return sorted({f"{hf_dir}/{shard}" for shard in weight_map.values()})


def remove_stale_shards(hf_dir: str) -> list[str]:
    """Delete safetensors files under ``hf_dir`` that the index does not reference.

    A re-export shards differently from the trainer's export (1 GB shards vs the default), so
    the broken files survive beside the new ones; ``transformers`` prefers a bare
    ``model.safetensors`` over the index, so a stale one would be loaded instead of the fix.
    """
    fs = _fs()
    live = set(index_shards(hf_dir))
    stale = sorted(f"gs://{p}" for p in fs.glob(f"{hf_dir.rstrip('/')}/*.safetensors") if f"gs://{p}" not in live)
    for path in stale:
        fs.rm(path)
        logger.info("removed stale shard %s", path)
    return stale


def verify_export(hf_dir: str, hidden_dim: int) -> None:
    """Fail loudly unless the embedding's hidden axis is full width in the indexed shards."""
    for path in index_shards(hf_dir):
        shapes = safetensors_shapes(path)
        if EMBED_KEY in shapes:
            if shapes[EMBED_KEY][1] != hidden_dim:
                raise RuntimeError(f"{path}: {EMBED_KEY} has shape {shapes[EMBED_KEY]}, expected hidden {hidden_dim}")
            logger.info("verified %s: %s = %s", path, EMBED_KEY, shapes[EMBED_KEY])
            return
    raise RuntimeError(f"{EMBED_KEY} not found in any indexed shard under {hf_dir}")


def reexport(result_path: str, use_cpu: bool) -> str:
    plan, tokenizer_name, output_path = load_cell(result_path)
    output_path = output_path.rstrip("/")
    checkpoint = latest_checkpoint_path(f"{output_path}/checkpoints")
    if checkpoint is None:
        raise RuntimeError(f"no checkpoint under {output_path}/checkpoints")
    step_dir = posixpath.basename(checkpoint.rstrip("/"))
    hf_dir = f"{output_path}/hf/{step_dir}"
    fs = _fs()
    if fs.exists(f"{hf_dir}/{OK_MARKER}"):
        logger.info("skip (already re-exported): %s", hf_dir)
        return hf_dir

    model_config = model_config_from_plan(plan)
    tokenizer = load_tokenizer(tokenizer_name)
    converter = model_config.hf_checkpoint_converter().replaced(tokenizer=tokenizer)
    vocab = Axis("vocab", len(tokenizer))
    logger.info(
        "re-exporting %s (hidden %d, %d layers) from %s",
        plan["run_name"],
        plan["hidden_dim"],
        plan["num_layers"],
        checkpoint,
    )

    axis_type = AxisType.Explicit if model_config.requires_explicit_mesh_axes else AxisType.Auto
    with ExitStack() as stack:
        stack.enter_context(local_cpu_mesh(axis_type) if use_cpu else accelerator_mesh(axis_type))
        model = eqx.filter_eval_shape(model_config.build, vocab, key=jax.random.PRNGKey(0))
        trainable, non_trainable = eqx.partition(model, is_inexact_arrayish)
        trainable = load_checkpoint(trainable, checkpoint, subpath="model")
        model = eqx.combine(trainable, non_trainable)
        converter.save_pretrained(model, hf_dir, save_tokenizer=True, max_shard_size=MAX_SHARD_BYTES)

    retire_stale_weights(hf_dir)
    verify_export(hf_dir, plan["hidden_dim"])
    with fsspec.open(f"{hf_dir}/{OK_MARKER}", "w") as f:
        f.write(json.dumps({"checkpoint": checkpoint, "hidden_dim": plan["hidden_dim"]}))
    logger.info("re-exported %s", hf_dir)
    return hf_dir


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", help="Natural-sweep method whose finished cells to re-export.")
    ap.add_argument("--swarm", help="OLMix swarm corpus whose finished mixtures to re-export.")
    ap.add_argument("--region", default="us-east5", help="Region bucket holding the swarm results (with --swarm).")
    ap.add_argument("--results-prefix", default=RESULTS_PREFIX)
    ap.add_argument("--only", nargs="+", default=None, help="Only cells whose run name contains one of these.")
    ap.add_argument("--max-hidden", type=int, default=None, help="Skip cells wider than this (host RAM bound).")
    ap.add_argument("--no-cpu", action="store_true", help="Use the job's accelerators instead of the host CPU.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if bool(args.method) == bool(args.swarm):
        raise SystemExit("pass exactly one of --method or --swarm")
    paths = (
        result_paths(args.method, args.results_prefix) if args.method else swarm_result_paths(args.swarm, args.region)
    )
    if args.only:
        paths = [p for p in paths if any(sub in p for sub in args.only)]
    if args.max_hidden is not None:
        kept = []
        for p in paths:
            if load_cell(p)[0]["hidden_dim"] <= args.max_hidden:
                kept.append(p)
        paths = kept
    logger.info("%d cells to re-export", len(paths))
    if args.dry_run:
        for p in paths:
            print(p)
        return
    failures = []
    for p in paths:
        try:
            reexport(p, use_cpu=not args.no_cpu)
        except Exception as exc:  # keep going; one bad cell must not block the rest
            logger.exception("FAILED %s: %s", p, exc)
            failures.append(p)
    if failures:
        raise SystemExit(f"{len(failures)} cells failed: {failures}")


if __name__ == "__main__":
    main()
