# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Nemotron-CC synthetic data on TPU: Mistral NeMo 12B Instruct under vLLM (tpu-inference).

Nemotron-CC generated with Mistral NeMo 12B Instruct (FP8, TensorRT-LLM), top-p 0.9, temperature 0.5. Here
the bf16 HF checkpoint at ``MODEL_REVISION`` (the repo as of 2024-08-20) runs under the Marin vLLM and
tpu-inference forks with ``MODEL_IMPL_TYPE=vllm`` (vLLM's PyTorch Mistral via torchax; tpu-inference has no
JAX port of ``MistralForCausalLM``) and a bf16 KV cache.

Two modes, one Iris TPU job each. A coordinator downloads the weights once, builds every request on the
host, splits them across engines (one per chip by default), and runs one worker process per engine:

- ``generate``: documents (``id, text, quality``) are segmented per task (``sdg_text.segments``), wrapped in
  the task prompt and chat template, and sampled. Raw rows go to ``{output}/raw/``; ``sdg_post.py``
  post-processes them.
- ``score``: rows ``request_id, task, segment, continuation`` are teacher-forced after the task prompt; the
  continuation's token log-probs go to ``{output}/scores/``. Comparing chat templates, and released outputs
  against our own samples, checks the prompt format and sampling against the release.

Workers write one file per chunk of ``--chunk`` requests (one ``generate`` call, so batches stay full except
at the chunk's tail) and skip chunks already written, so a preempted job resumes where it stopped.

A tail helper (``--help-part i/K``) speeds up a shard another job is already generating: it splits the shard's
missing chunks into K slices, works backwards from the top of slice i, and stops at the first chunk some
other worker has written. The running job goes forwards and skips what helpers wrote, so workers meet with
at most one chunk generated twice, and the output is the same as one worker's.
"""

import argparse
import gzip
import json
import logging
import multiprocessing
import os
import subprocess
import sys
import time
from enum import StrEnum
from pathlib import Path

from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.buckets import filesystem_for

from experiments.nemotron_repro.kenlm_probe import PERPLEXITY_CAP
from experiments.nemotron_repro.sdg_text import (
    HIGH_QUALITY_TASKS,
    LOW_QUALITY_TASKS,
    TASKS,
    TEMPERATURE,
    TOP_P,
    Task,
    Tokenizer,
    counted_lines,
    join_segments,
    max_segment_tokens,
)

logger = logging.getLogger(__name__)

MODEL = "mistralai/Mistral-Nemo-Instruct-2407"
MODEL_REVISION = "e17a136e1dcba9c63ad771f2c85c1c312c563e6b"
# The HF-format weights only; the repo also holds a duplicate consolidated (Mistral-format) checkpoint.
MODEL_FILES = [
    "config.json",
    "generation_config.json",
    "model-*.safetensors",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
]
# Prompt (<= 2,000 tokens with the distill task) plus the longest output (1,600).
MAX_MODEL_LEN = 4096
CHUNK = 20_000
WORKDIR = Path("/app/nemotron_sdg_work")
# Processes that build requests on the host (launch_sdg requests 16 CPUs).
REQUEST_WORKERS = 16


class Mode(StrEnum):
    GENERATE = "generate"
    SCORE = "score"


class Template(StrEnum):
    """How (system, user) become the prompt string."""

    HF = "hf"
    """The model repo's chat template: ``<s>[INST]{system}\\n\\n{user}[/INST]``."""
    NEMO_SKILLS = "nemo_skills"
    """NeMo-Skills' mistral-instruct template (2024-10-23): ``<s> {system}[INST] {user} [/INST] ``."""
    NO_SYSTEM = "no_system"
    """The repo template without the system prompt: ``<s>[INST]{user}[/INST]``."""


def prompt_ids(tokenizer: Tokenizer, template: Template, system: str, user: str) -> list[int]:
    if template == Template.HF:
        return tokenizer.chat_ids(system, user)
    text = {
        Template.NEMO_SKILLS: f"<s> {system}[INST] {user} [/INST] ",
        Template.NO_SYSTEM: f"<s>[INST]{user}[/INST]",
    }[template]
    return tokenizer.hf.encode(text, add_special_tokens=False)


def read_jsonl(url: str, shard: int = 0, num_shards: int = 1) -> list[dict]:
    """Rows of every file matching the glob ``url`` (files ``shard::num_shards`` of the sorted matches)."""
    fs, path = filesystem_for(url)
    rows = []
    for file in sorted(fs.glob(path))[shard::num_shards]:
        with fs.open(file, "rb") as f, gzip.open(f, "rt", encoding="utf-8") as g:
            rows.extend(json.loads(line) for line in g if line.strip())
    return rows


def write_jsonl(url: str, rows: list[dict]) -> None:
    fs, path = filesystem_for(url)
    with fs.open(path, "wb") as f, gzip.open(f, "wt", encoding="utf-8") as g:
        for row in rows:
            g.write(json.dumps(row, ensure_ascii=False) + "\n")


def sdg_tier(doc: dict) -> str | None:
    """Which synthetic tasks a document feeds. Released High documents have synthetic data iff they pass
    NeMo Curator's heuristic cascade and the perplexity cap (``heuristics``/``perplexity``, absent for
    released inputs); every Low document left after the low-tier filters is rephrased."""
    label = doc.get("label", doc.get("quality"))
    if label == "high" and doc.get("heuristics") is None and doc.get("perplexity", 0.0) <= PERPLEXITY_CAP:
        return "high"
    if label == "low":
        return "low"
    return None


_REQUEST_STATE: dict = {}
TASKS_FOR_TIER = {"high": HIGH_QUALITY_TASKS, "low": LOW_QUALITY_TASKS}


def _document_requests(doc: dict) -> list[str]:
    """One document's generation requests, JSON-serialized (compact to ship back from a pool worker)."""
    tier = sdg_tier(doc)
    if tier is None:
        return []
    tokenizer, template, limits = _REQUEST_STATE["tokenizer"], _REQUEST_STATE["template"], _REQUEST_STATE["limits"]
    document_tokens, counted = counted_lines(doc["text"], tokenizer)
    requests = []
    for task in TASKS_FOR_TIER[tier]:
        config = TASKS[task]
        for index, segment in enumerate(join_segments(document_tokens, counted, config, limits[task])):
            ids = prompt_ids(tokenizer, template, config.system_prompt, config.prompt_template.format(document=segment))
            request = {
                "request_id": f"{doc['id']}:{task}:{index}",
                "id": doc["id"],
                "quality": tier,
                "task": str(task),
                "segment_index": index,
                "segment": segment,
                "prompt_ids": ids,
            }
            requests.append(json.dumps(request))
    return requests


def _init_request_worker(tokenizer_path: str, template: Template) -> None:
    from transformers import AutoTokenizer  # noqa: PLC0415

    tokenizer = Tokenizer(AutoTokenizer.from_pretrained(tokenizer_path))
    _REQUEST_STATE.update(
        tokenizer=tokenizer,
        template=template,
        limits={task: max_segment_tokens(tokenizer, config) for task, config in TASKS.items()},
    )


def generation_requests(docs: list[dict], tokenizer_path: str, template: Template, workers: int) -> list[str]:
    """Every (document, task, segment) prompt as a JSON line, in document order: high-quality documents get
    all five tasks, low-quality ones the Wikipedia rephrasing. ``workers`` spawned processes (each loading
    the tokenizer; a forked Rust tokenizer stalls) share the work."""
    with multiprocessing.get_context("spawn").Pool(
        workers, initializer=_init_request_worker, initargs=(tokenizer_path, template)
    ) as pool:
        return [r for requests in pool.imap(_document_requests, docs, chunksize=64) for r in requests]


def scoring_requests(rows: list[dict], tokenizer: Tokenizer, templates: list[Template]) -> list[dict]:
    """``rows``: ``request_id, task, segment, continuation``; one request per (row, template)."""
    requests = []
    for row in rows:
        config = TASKS[Task(row["task"])]
        continuation = tokenizer.hf.encode(row["continuation"], add_special_tokens=False)
        for template in templates:
            ids = prompt_ids(
                tokenizer, template, config.system_prompt, config.prompt_template.format(document=row["segment"])
            )
            requests.append(
                {
                    **{k: v for k, v in row.items() if k not in ("segment", "continuation")},
                    "template": str(template),
                    "prompt_ids": ids,
                    "continuation_ids": continuation,
                }
            )
    return requests


def run_worker(args: argparse.Namespace) -> None:
    """One engine over its share of the requests (``{workdir}/requests/engine-<k>.jsonl``)."""
    import jax  # noqa: PLC0415
    from vllm import LLM  # noqa: PLC0415

    logger.info("engine %d sees %s", args.engine, jax.devices())
    llm = LLM(
        model=args.model_path,
        tokenizer_mode="hf",
        tensor_parallel_size=len(jax.devices()),
        max_model_len=MAX_MODEL_LEN,
        enable_prefix_caching=args.mode == Mode.GENERATE,
        kv_cache_dtype=args.kv_cache_dtype,
        max_num_seqs=args.max_num_seqs,
        seed=args.seed + args.engine,
        # Prompt log-probs materialize vocabulary-wide logits for every scheduled prompt token, so scoring
        # leaves HBM headroom and prefills in smaller batches.
        **({"gpu_memory_utilization": 0.6, "max_num_batched_tokens": 2048} if args.mode == Mode.SCORE else {}),
    )
    # vLLM resolves its platform when the engine loads; importing SamplingParams earlier fails on TPU.
    from vllm import SamplingParams  # noqa: PLC0415

    with open(Path(args.workdir) / "requests" / f"engine-{args.engine}.jsonl") as f:
        requests = [json.loads(line) for line in f]
    subdir = "raw" if args.mode == Mode.GENERATE else "scores"
    num_chunks = -(-len(requests) // args.chunk)

    def chunk_url(index: int) -> str:
        return f"{args.output}/{subdir}/engine-{args.engine:02d}-chunk-{index:05d}.jsonl.gz"

    fs, _ = filesystem_for(args.output)
    helper = args.help_part is not None
    if helper:
        written = {index for index in range(num_chunks) if fs.exists(filesystem_for(chunk_url(index))[1])}
        order = helper_chunks(num_chunks, written, *args.help_part)
        logger.info("helper %d/%d: %d of %d chunks written; working down from %s", *args.help_part,
                    len(written), num_chunks, order[0] if order else None)  # fmt: skip
    else:
        order = range(num_chunks)
    for index in order:
        if fs.exists(filesystem_for(chunk_url(index))[1]):
            if helper:
                logger.info("helper reached chunk %d, already written; stopping", index)
                break
            continue
        start = index * args.chunk
        chunk = requests[start : start + args.chunk]
        t0 = time.monotonic()
        if args.mode == Mode.GENERATE:
            params = [
                SamplingParams(temperature=TEMPERATURE, top_p=TOP_P, max_tokens=TASKS[Task(r["task"])].max_output_tokens)
                for r in chunk
            ]
            outputs = llm.generate([{"prompt_token_ids": r["prompt_ids"]} for r in chunk], params, use_tqdm=False)
            rows = []
            for r, out in zip(chunk, outputs, strict=True):
                completion = out.outputs[0]
                rows.append(
                    {
                        **{k: v for k, v in r.items() if k != "prompt_ids"},
                        "prompt_tokens": len(r["prompt_ids"]),
                        "response": completion.text,
                        "output_tokens": len(completion.token_ids),
                        "finish_reason": completion.finish_reason,
                    }
                )
            produced = sum(row["output_tokens"] for row in rows)
        else:
            params = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0)
            outputs = llm.generate(
                [{"prompt_token_ids": r["prompt_ids"] + r["continuation_ids"]} for r in chunk], params, use_tqdm=False
            )
            rows = []
            for r, out in zip(chunk, outputs, strict=True):
                n_prompt = len(r["prompt_ids"])
                logprobs = [
                    out.prompt_logprobs[n_prompt + i][token].logprob for i, token in enumerate(r["continuation_ids"])
                ]
                rows.append(
                    {
                        **{k: v for k, v in r.items() if k not in ("prompt_ids", "continuation_ids")},
                        "prompt_tokens": n_prompt,
                        "continuation_tokens": len(logprobs),
                        "logprob_sum": sum(logprobs),
                        "logprobs_head": logprobs[:32],
                    }
                )
            produced = sum(row["continuation_tokens"] for row in rows)
        secs = time.monotonic() - t0
        write_jsonl(chunk_url(index), rows)
        logger.info(
            "engine %d chunk %d: %d requests, %d tokens in %.0fs (%.0f tok/s)",
            args.engine, index, len(chunk), produced, secs, produced / max(secs, 1e-9),
        )  # fmt: skip


def helper_chunks(num_chunks: int, written: set[int], part: int, parts: int) -> list[int]:
    """Chunk indices a ``part``/``parts`` tail helper visits: from the top of its slice of the missing chunks
    down to chunk 0 (the worker stops at the first one already written)."""
    missing = [index for index in range(num_chunks) if index not in written]
    if not missing:
        return []
    top = missing[(part + 1) * len(missing) // parts - 1]
    return list(range(top, -1, -1))


def download_model(workdir: Path) -> str:
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    return snapshot_download(
        MODEL, revision=MODEL_REVISION, allow_patterns=MODEL_FILES, local_dir=str(workdir / "model")
    )


def run_coordinator(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer  # noqa: PLC0415

    workdir = Path(args.workdir)
    (workdir / "requests").mkdir(parents=True, exist_ok=True)
    model_path = download_model(workdir)
    rows = read_jsonl(args.input, args.shard, args.num_shards)
    if args.mode == Mode.GENERATE:
        requests = generation_requests(rows, model_path, Template(args.templates[0]), REQUEST_WORKERS)
    else:
        tokenizer = Tokenizer(AutoTokenizer.from_pretrained(model_path))
        requests = [json.dumps(r) for r in scoring_requests(rows, tokenizer, [Template(t) for t in args.templates])]
    del rows
    if args.limit is not None:
        requests = requests[: args.limit]
    if args.chips_per_engine not in (1, args.num_chips):
        raise ValueError("--chips-per-engine must be 1 (one engine per chip) or --num-chips (one engine)")
    num_engines = args.num_chips // args.chips_per_engine
    if args.help_part is not None and num_engines != 1:
        raise ValueError("a tail helper runs one engine per host, matching the v5e jobs it helps")
    logger.info("%d %s requests over %d engines", len(requests), args.mode, num_engines)
    for engine in range(num_engines):
        with open(workdir / "requests" / f"engine-{engine}.jsonl", "w") as f:
            for line in requests[engine::num_engines]:
                f.write(line + "\n")
    # The engines load a 24.5 GB model on this host; the coordinator only waits from here on.
    del requests

    procs = []
    for engine in range(num_engines):
        env = dict(os.environ, MODEL_IMPL_TYPE="vllm", VLLM_ENABLE_V1_MULTIPROCESSING="0")
        if num_engines > 1:
            # One single-chip engine per chip (the ReScraper TPU pattern).
            env.update(
                TPU_VISIBLE_CHIPS=str(engine),
                TPU_VISIBLE_DEVICES=str(engine),
                TPU_CHIPS_PER_PROCESS_BOUNDS="1,1,1",
                TPU_PROCESS_BOUNDS="1,1,1",
                TPU_PROCESS_PORT=str(8476 + engine),
            )
        cmd = [
            *(sys.executable, "-m", "experiments.nemotron_repro.sdg", "--worker", "--engine", str(engine)),
            *("--mode", args.mode, "--workdir", str(workdir), "--model-path", model_path),
            *("--output", args.output, "--kv-cache-dtype", args.kv_cache_dtype, "--seed", str(args.seed)),
            *("--chunk", str(args.chunk), "--max-num-seqs", str(args.max_num_seqs)),
            *(("--help-part", "/".join(map(str, args.help_part))) if args.help_part is not None else ()),
        ]
        procs.append(subprocess.Popen(cmd, env=env))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f"engine exit codes {codes}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=list(Mode), required=True)
    parser.add_argument("--input", help="gs:// glob of jsonl.gz rows (documents, or rows to score).")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--shard",
        type=int,
        nargs="+",
        default=[0],
        help="input files shard::num_shards. On a multi-host slice, one shard per host: the Iris task index picks "
        "the host's shard and fills the {shard} placeholder of --output.",
    )
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--templates", nargs="+", default=[Template.HF], choices=list(Template))
    parser.add_argument("--num-chips", type=int, default=4)
    parser.add_argument("--chips-per-engine", type=int, default=1)
    parser.add_argument("--kv-cache-dtype", default="bfloat16")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chunk", type=int, default=CHUNK, help="requests per generate call and output file")
    parser.add_argument("--max-num-seqs", type=int, default=256, help="vLLM concurrent sequences per engine")
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--help-part",
        nargs="+",
        help="tail helper part i/K (1 <= i < K) of a shard another job is generating; per host on a multi-host "
        "slice, like --shard",
    )
    parser.add_argument("--workdir", default=str(WORKDIR))
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--engine", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--model-path", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.shard, args.output = host_shard(args.shard, args.output)
    if args.help_part is not None:
        args.help_part = help_part(args.help_part[host_index(len(args.help_part))])
    if args.worker:
        run_worker(args)
    else:
        run_coordinator(args)


def host_index(num_values: int) -> int:
    """This host's index into a per-host argument list: 0 for one value, else the Iris task index."""
    if num_values == 1:
        return 0
    info = get_job_info()
    if info is None or int(os.environ["IRIS_NUM_TASKS"]) != num_values:
        raise ValueError(f"{num_values} per-host values need an Iris job with one task per value")
    return info.task_index


def host_shard(shards: list[int], output: str) -> tuple[int, str]:
    """This host's (shard, output): the only shard, or on a multi-host slice the task index's own."""
    if len(shards) == 1:
        return shards[0], output
    if "{shard}" not in output:
        raise ValueError("--output needs a {shard} placeholder when one job runs several shards")
    shard = shards[host_index(len(shards))]
    return shard, output.format(shard=shard)


def help_part(value: str) -> tuple[int, int]:
    """``i/K`` -> (i, K), with 1 <= i < K (part 0 is the running job itself)."""
    part, parts = (int(x) for x in value.split("/"))
    if not 1 <= part < parts:
        raise ValueError(f"--help-part {value}: need 1 <= i < K")
    return part, parts


if __name__ == "__main__":
    main()
