# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submit one ``sdg.py`` TPU job: TPU extras plus the Marin vLLM/tpu-inference forks, preemptible.

    uv run python -m experiments.nemotron_repro.launch_sdg --name sdg-pilot-gen --region us-central1 \\
        --tpu-type v5p-8 -- --mode generate --input gs://.../docs.jsonl.gz --output gs://.../gen
"""

import argparse
import logging
import os
import pathlib
import re

from iris.cli.connect import connect_controller
from iris.client.client import IrisClient
from iris.cluster.constraints import Constraint, ConstraintOp, WellKnownAttribute, preemptible_constraint
from iris.cluster.types import Entrypoint, EnvironmentSpec, ResourceSpec, tpu_device
from iris.rpc import job_pb2
from marin.external_dependencies import TPU_INFERENCE_FORK_REQUIREMENT, VLLM_FORK_REQUIREMENT

logger = logging.getLogger(__name__)

MODULE = "experiments.nemotron_repro.sdg"
# Tracked files the job never reads, kept out of the 25 MB workspace bundle (as the CLI jobs' --exclude does).
BUNDLE_EXCLUDE = re.compile(
    r"^\.cache/|^experiments/scaling_law_sweeps/dclm_core/custom_tasks/|^vendor/evalchemy/|^docs/|^mixtrends\.html$"
    r"|^scripts/ray_multihost_vllm/|^experiments/baseline_collection/[^/]*\.html$|^tests/"
)
# Chips per host (an Iris task).
TPU_CHIPS = {"v4-8": 4, "v5litepod-4": 4, "v5litepod-8": 8, "v5litepod-16": 4, "v5p-8": 4, "v6e-4": 4, "v6e-8": 8}
# Mistral NeMo 12B in bf16 is 24.5 GB: one engine per 95 GB v5p chip; on 16-32 GB v4/v5e/v6e chips one engine
# spans the host.
CHIPS_PER_ENGINE = {
    "v4-8": 4,
    "v5litepod-4": 4,
    "v5litepod-8": 8,
    "v5litepod-16": 4,
    "v5p-8": 1,
    "v6e-4": 4,
    "v6e-8": 8,
}
# A v5litepod-16 runs one independent engine per host, each on its own shard (sdg.py --shard s0 s1 s2 s3):
# these bounds confine each host's JAX process to its local 2x2 chips, as the fast_curation fleets do.
MULTIHOST_ENV = {"v5litepod-16": {"TPU_PROCESS_BOUNDS": "1,1,1", "TPU_CHIPS_PER_PROCESS_BOUNDS": "2,2,1"}}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--tpu-type", default="v5p-8", choices=sorted(TPU_CHIPS))
    parser.add_argument("--priority", choices=["interactive", "batch"], default="interactive")
    parser.add_argument("--memory", default="200GB")
    parser.add_argument("--config", default="lib/iris/config/marin.yaml")
    parser.add_argument("sdg_args", nargs=argparse.REMAINDER, help="arguments after -- go to sdg.py")
    args = parser.parse_args()
    sdg_args = args.sdg_args[1:] if args.sdg_args[:1] == ["--"] else args.sdg_args
    sdg_args += [
        "--num-chips",
        str(TPU_CHIPS[args.tpu_type]),
        "--chips-per-engine",
        str(CHIPS_PER_ENGINE[args.tpu_type]),
    ]
    with (
        connect_controller(config_file=pathlib.Path(args.config)) as endpoint,
        IrisClient.remote(
            endpoint.url, workspace=pathlib.Path.cwd(), credentials=endpoint.credentials, bundle_exclude=BUNDLE_EXCLUDE
        ) as client,
    ):
        job = client.submit(
            entrypoint=Entrypoint.from_command("python", "-m", MODULE, *sdg_args),
            name=args.name,
            resources=ResourceSpec(cpu=16, memory=args.memory, disk="100GB", device=tpu_device(args.tpu_type)),
            environment=EnvironmentSpec(
                extras=["tpu"],
                pip_packages=[VLLM_FORK_REQUIREMENT, TPU_INFERENCE_FORK_REQUIREMENT],
                # The model repo is gated, so the weights download needs the submitter's HF token.
                env_vars={
                    "VLLM_TARGET_DEVICE": "tpu",
                    "UV_TORCH_BACKEND": "cpu",
                    "HF_TOKEN": os.environ["HF_TOKEN"],
                    **MULTIHOST_ENV.get(args.tpu_type, {}),
                },
            ),
            constraints=[
                preemptible_constraint(True),
                Constraint.create(
                    key=WellKnownAttribute.REGION,
                    op=ConstraintOp.IN,
                    values=[args.region],
                    mode=job_pb2.CONSTRAINT_MODE_REQUIRED,
                ),
            ],
            max_retries_preemption=100,
            max_retries_failure=2,
            priority_band=(
                job_pb2.PRIORITY_BAND_INTERACTIVE if args.priority == "interactive" else job_pb2.PRIORITY_BAND_BATCH
            ),
        )
        logger.info("Submitted %s (%s/%s): %s", args.name, args.tpu_type, args.region, job.job_id)


if __name__ == "__main__":
    main()
