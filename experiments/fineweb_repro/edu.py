# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FineWeb-Edu scoring for the 400M-1x reproduction, with Hugging Face's classifier and annotation code.

FineWeb-Edu (v1.0.0, 2024-06-02) is FineWeb after dedup and PII with ``int_score >= 3``
(``fineweb-edu-score-2``: ``>= 2``), scored by ``HuggingFaceFW/fineweb-edu-classifier`` with that repo's
``src/run_edu_bert.py``. This builds a Python 3.10 environment with torch/transformers as PyPI served
them on the release day, pins the classifier revision, and runs ``run_edu_scores.py`` (that script's
``compute_scores``) on a JSONL file from GCS, once per requested dtype. HF scored on CUDA; ``--device
tpu`` runs the same code through torch_xla (2.3.0, the release paired with that day's torch 2.3.0),
which is the only practical way to score the full corpus::

    uv run iris --cluster marin job run --region us-central2 --tpu v4-8 \\
        --enable-extra-resources --memory 64GB --no-wait --job-name fineweb-repro-edu-tpu \\
        -e HF_TOKEN "$HF_TOKEN" -- python -m experiments.fineweb_repro.edu --device tpu \\
        --input gs://.../released/fineweb_edu_pilot.jsonl.gz --key-columns file_path url \\
        --output-prefix gs://.../edu/released_pilot --dtypes bfloat16 float32

``--device cpu --threads N`` scores on the host CPU instead (a diagnostic; slow).
"""

import argparse
import json
import logging
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from rigging.filesystem.buckets import filesystem_for

from experiments.fineweb_repro.fineweb_runtime import WORKDIR, build_venv, isolated_env, pip_freeze

logger = logging.getLogger(__name__)

EDU_SNAPSHOT = "2024-06-02T00:00:00Z"
LIBTPU_INDEX = "https://storage.googleapis.com/libtpu-releases/index.html"


@dataclass(frozen=True)
class DeviceEnv:
    requirements: tuple[str, ...]
    resolver_args: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = ()
    snapshot: str = EDU_SNAPSHOT
    """``uv --exclude-newer`` instant for the environment."""


DEVICE_ENVS = {
    "cpu": DeviceEnv(("torch", "transformers")),
    # torch_xla[tpu] pins a dev build of libtpu-nightly, published only on Google's flat index.
    "tpu": DeviceEnv(
        ("torch==2.3.0", "torch_xla[tpu]==2.3.0", "transformers"),
        resolver_args=("--prerelease", "allow", "-f", LIBTPU_INDEX),
        env=(("PJRT_DEVICE", "TPU"),),
    ),
    # torch_xla 2.3's libtpu cannot initialize v5e/v5p/v6e hosts ("Couldn't allocate MSIX interrupts");
    # 2.8 (with libtpu from PyPI) runs on every current TPU generation.
    "tpu2025": DeviceEnv(
        ("torch==2.8.0", "torch_xla[tpu]==2.8.0", "transformers"),
        env=(("PJRT_DEVICE", "TPU"),),
        snapshot="2025-09-01T00:00:00Z",
    ),
}
# Latest commit (2024-11-17, metadata only); the weights are unchanged since the 2024-06-02 release.
CLASSIFIER_REVISION = "284663cbb2dabf9bda30d8f8cc49601251ee1631"
RUNNER = Path(__file__).with_name("run_edu_scores.py")


def python_libdir(python: Path) -> str:
    probe = "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"
    libdir = subprocess.run([str(python), "-c", probe], check=True, stdout=subprocess.PIPE, text=True).stdout.strip()
    if not list(Path(libdir).glob("libpython3*.so*")):
        raise RuntimeError(f"no shared libpython under {libdir}; torch_xla cannot load")
    return libdir


def score_files(
    python: Path,
    env: dict[str, str],
    jobs: list[dict],
    work: Path,
    key_columns: list[str],
    dtype: str,
    device: str,
    model_name: str = "HuggingFaceFW/fineweb-edu-classifier",
    revision: str = CLASSIFIER_REVISION,
) -> dict:
    """Run ``run_edu_scores.py`` over local ``[{input, output}]`` jobs; all TPU chips when ``device == "tpu"``."""
    jobs_file = work / "jobs.json"
    jobs_file.write_text(json.dumps(jobs))
    command = [
        str(python),
        str(RUNNER),
        "--jobs",
        str(jobs_file),
        "--model-name",
        model_name,
        "--revision",
        revision,
        "--key-columns",
        *key_columns,
        "--dtype",
        dtype,
        "--device",
        "xla" if device in ("tpu", "tpu2025") else "auto",
        "--stats-prefix",
        str(work / "stats"),
    ]
    completed = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True, env=env)
    result_lines = [line for line in completed.stdout.splitlines() if line.startswith("RESULT ")]
    if len(result_lines) != 1:
        raise RuntimeError(f"edu runner printed {len(result_lines)} RESULT lines")
    return json.loads(result_lines[0][len("RESULT ") :])


def _scores_url(output_prefix: str, inputs_prefix: str, source: str) -> str:
    """``<output-prefix>/<path under inputs-prefix>`` with ``.jsonl.gz`` -> ``.scores.jsonl.gz``."""
    relative = source[len(inputs_prefix.rstrip("/")) + 1 :]
    return f"{output_prefix.rstrip('/')}/{relative.removesuffix('.jsonl.gz')}.scores.jsonl.gz"


def score_tree(args, python: Path, env: dict[str, str], packages: list[str]) -> None:
    """Score every ``*.jsonl.gz`` under ``--inputs-prefix`` in rounds of ``--files-per-round``, skipping done files."""
    fs, path = filesystem_for(args.inputs_prefix)
    sources = sorted(f"gs://{p}" for p in fs.glob(f"{path}/**/*.jsonl.gz"))
    if args.include:
        sources = [s for s in sources if any(pattern in s for pattern in args.include)]
        if not sources:
            raise ValueError(f"--include {args.include} matches no input file")
    sources = sources[args.shard :: args.num_shards]
    out_fs, _ = filesystem_for(args.output_prefix)
    todo = [s for s in sources if not out_fs.exists(_scores_url(args.output_prefix, args.inputs_prefix, s))]
    logger.info("%d input files under %s, %d to score", len(sources), args.inputs_prefix, len(todo))
    for start in range(0, len(todo), args.files_per_round):
        round_sources = todo[start : start + args.files_per_round]
        with tempfile.TemporaryDirectory(dir=args.workdir) as tmp:
            jobs = []
            for i, source in enumerate(round_sources):
                local_in, local_out = Path(tmp) / f"in_{i}.jsonl.gz", Path(tmp) / f"out_{i}.scores.jsonl.gz"
                src_fs, src_path = filesystem_for(source)
                src_fs.get(src_path, str(local_in))
                jobs.append({"input": str(local_in), "output": str(local_out), "source": source})
            result = score_files(
                python, env, jobs, Path(tmp), args.key_columns, args.dtypes[0], args.device, args.model_name, args.revision
            )
            for job in jobs:
                url = _scores_url(args.output_prefix, args.inputs_prefix, job["source"])
                dst_fs, dst_path = filesystem_for(url)
                dst_fs.put(job["output"], dst_path)
            logger.info("[%d/%d files] %s", start + len(round_sources), len(todo), result)
    out_fs2, manifest = filesystem_for(f"{args.output_prefix.rstrip('/')}/_scoring.json")
    with out_fs2.open(manifest, "w") as f:
        f.write(
            json.dumps(
                {
                    "model_name": args.model_name,
                    "revision": args.revision,
                    "snapshot": EDU_SNAPSHOT,
                    "dtype": args.dtypes[0],
                    "packages": packages,
                }
            )
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="One gs:// JSONL(.gz) with a text column (parity checks).")
    source.add_argument("--inputs-prefix", help="Score every *.jsonl.gz under this gs:// prefix.")
    parser.add_argument(
        "--output-prefix",
        required=True,
        help="--input: writes <prefix>_<device>_<dtype>.jsonl.gz and .json. --inputs-prefix: mirrors the tree.",
    )
    parser.add_argument("--key-columns", nargs="+", required=True)
    parser.add_argument(
        "--model-name",
        default="HuggingFaceFW/fineweb-edu-classifier",
        help="Any BertForSequenceClassification regression scorer of the same design (e.g. NeMo Curator's).",
    )
    parser.add_argument("--revision", default=CLASSIFIER_REVISION)
    parser.add_argument("--dtypes", nargs="+", default=["bfloat16"], choices=["bfloat16", "float32"])
    parser.add_argument("--device", choices=sorted(DEVICE_ENVS), required=True)
    parser.add_argument("--threads", type=int, help="torch CPU threads (the job's --cpu); required with --device cpu.")
    parser.add_argument("--files-per-round", type=int, default=8, help="--inputs-prefix: files per runner call.")
    parser.add_argument("--shard", type=int, default=0, help="--inputs-prefix: interleaved shard of the input files.")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument(
        "--include",
        nargs="+",
        help="--inputs-prefix: only input files whose path contains one of these strings (e.g. dump names), "
        "selected before sharding; for a helper job that takes over part of a slow shard.",
    )
    parser.add_argument("--workdir", type=Path, default=WORKDIR)
    args = parser.parse_args()

    if args.device == "cpu" and args.threads is None:
        parser.error("--device cpu needs --threads")
    if args.inputs_prefix and len(args.dtypes) != 1:
        parser.error("--inputs-prefix scores one dtype")
    device_env = DEVICE_ENVS[args.device]
    root = args.workdir / f"edu-{args.device}-{device_env.snapshot[:10]}"
    python = build_venv(root, device_env.snapshot, device_env.requirements, resolver_args=device_env.resolver_args)
    extra = dict(device_env.env)
    if args.device in ("tpu", "tpu2025"):
        # torch_xla's _XLAC links libpython3.10.so, which uv's managed Python ships outside the loader path.
        extra["LD_LIBRARY_PATH"] = python_libdir(python)
    if args.threads is not None:
        # torch sizes its pool from the host's cores, not the task's CPU allocation.
        extra |= {"OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads)}
    env = isolated_env(root, **extra)
    packages = pip_freeze(python)
    key_packages = {"torch", "torch-xla", "libtpu-nightly", "transformers", "tokenizers"}
    logger.info("edu runtime: %s", [p for p in packages if p.split("==")[0] in key_packages])
    args.workdir.mkdir(parents=True, exist_ok=True)

    if args.inputs_prefix:
        score_tree(args, python, env, packages)
        return
    with tempfile.TemporaryDirectory(dir=args.workdir) as tmp:
        local_in = Path(tmp) / Path(args.input).name
        fs, path = filesystem_for(args.input)
        fs.get(path, str(local_in))
        for dtype in args.dtypes:
            local_out = Path(tmp) / f"scores_{dtype}.jsonl.gz"
            jobs = [{"input": str(local_in), "output": str(local_out)}]
            result = score_files(
                python, env, jobs, Path(tmp), args.key_columns, dtype, args.device, args.model_name, args.revision
            )
            logger.info("scored %s", result)
            out_fs, out_path = filesystem_for(f"{args.output_prefix}_{args.device}_{dtype}.jsonl.gz")
            out_fs.put(str(local_out), out_path)
            with out_fs.open(out_path.removesuffix(".jsonl.gz") + ".json", "w") as f:
                f.write(
                    json.dumps(
                        {
                            **result,
                            "model_name": args.model_name,
                            "revision": args.revision,
                            "snapshot": EDU_SNAPSHOT,
                            "packages": packages,
                        }
                    )
                )


if __name__ == "__main__":
    main()
