# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score documents with the FineWeb-Edu classifier as Hugging Face's own annotation script does.

Executes inside the pinned environment built by ``edu`` (torch/transformers as PyPI served them on the
FineWeb-Edu release day), so it imports only the standard library, torch, and transformers.
``compute_scores`` is ``src/run_edu_bert.py`` from the classifier repository, verbatim: bf16 weights,
batches of 512 in input order, ``padding="longest", truncation=True``, ``score`` = the regression logit,
``int_score = int(round(max(0, min(score, 5))))``. The only change is I/O: local JSONL in and out instead
of ``load_dataset``/``push_to_hub`` (many files per call), and ``--device xla`` to run it on every local TPU
chip through torch_xla (``xmp.spawn``, one process per chip, files split round-robin). ``--dtype
float32`` is a diagnostic: HF ran bf16 on CUDA, and bf16 elsewhere rounds differently. Prints one
``RESULT {json}`` line.
"""

import argparse
import glob
import gzip
import json
import time

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BATCH_SIZE = 512
DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}


def score_files(args: argparse.Namespace, jobs: list[dict], device) -> dict:
    """HF's ``compute_scores`` over each job's input, in input order; returns counts and timing."""
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, revision=args.revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, revision=args.revision, torch_dtype=DTYPES[args.dtype]
    )
    model.to(device)

    def compute_scores(batch):
        inputs = tokenizer(batch[args.text_column], return_tensors="pt", padding="longest", truncation=True).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits.squeeze(-1).float().cpu().numpy()

        batch["score"] = logits.tolist()
        # Verbatim from HF; the int() is needed because round() of a numpy float32 returns a float32.
        batch["int_score"] = [int(round(max(0, min(score, 5)))) for score in logits]  # noqa: RUF046
        return batch

    start = time.time()
    docs = 0
    for job in jobs:
        opener = gzip.open if job["input"].endswith(".gz") else open
        with opener(job["input"], "rt") as f:
            rows = [json.loads(line) for line in f]
        with gzip.open(job["output"], "wt") as out:
            for i in range(0, len(rows), BATCH_SIZE):
                chunk = rows[i : i + BATCH_SIZE]
                batch = {args.text_column: [r[args.text_column] for r in chunk]}
                scored = compute_scores(batch)
                for row, score, int_score in zip(chunk, scored["score"], scored["int_score"], strict=True):
                    record = {k: row[k] for k in args.key_columns}
                    out.write(json.dumps({**record, "score": score, "int_score": int_score}) + "\n")
        docs += len(rows)
    return {"docs": docs, "files": len(jobs), "secs": time.time() - start, "device": str(device), "dtype": args.dtype}


def _xla_worker(index: int, args: argparse.Namespace, jobs: list[dict]) -> None:
    """One process per TPU chip (``xmp.spawn``); process ``i`` of ``n`` takes ``jobs[i::n]``."""
    import torch_xla.core.xla_model as xm  # noqa: PLC0415 -- only installed in the TPU environment
    import torch_xla.runtime as xr  # noqa: PLC0415

    ordinal, world = xr.global_ordinal(), xr.world_size()
    result = score_files(args, jobs[ordinal::world], xm.xla_device())
    with open(f"{args.stats_prefix}.{ordinal}.json", "w") as f:
        json.dump(result, f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--jobs", required=True, help='JSON file: [{"input": local JSONL(.gz), "output": local .jsonl.gz}].'
    )
    parser.add_argument("--model-name", default="HuggingFaceFW/fineweb-edu-classifier")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--key-columns", nargs="+", required=True)
    parser.add_argument("--dtype", choices=sorted(DTYPES), default="bfloat16")
    parser.add_argument(
        "--device",
        choices=["auto", "xla"],
        default="auto",
        help="auto = HF's choice (CUDA if present, else CPU); xla = every local TPU chip, one process each.",
    )
    parser.add_argument("--stats-prefix", required=True, help="Per-process stats files (xla).")
    args = parser.parse_args()
    with open(args.jobs) as f:
        jobs = json.load(f)

    if args.device == "xla":
        import torch_xla.distributed.xla_multiprocessing as xmp  # noqa: PLC0415 -- TPU environment only

        xmp.spawn(_xla_worker, args=(args, jobs))
        parts = []
        for path in sorted(glob.glob(f"{args.stats_prefix}.*.json")):
            with open(path) as f:
                parts.append(json.load(f))
        result = {
            "docs": sum(p["docs"] for p in parts),
            "files": sum(p["files"] for p in parts),
            "secs": max(p["secs"] for p in parts),
            "device": f"xla x{len(parts)}",
            "dtype": args.dtype,
        }
    else:
        result = score_files(args, jobs, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
