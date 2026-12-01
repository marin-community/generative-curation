# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Post-process ``sdg.py`` generations, compare them with the release, and build likelihood-test inputs.

``post``: raw rows (``{gen}/raw/*.jsonl.gz``) through ``sdg_text.postprocess``; Wikipedia rephrasings of one
document are joined in segment order. Writes ``--final-output`` (default ``{gen}/final.jsonl.gz``; ``id,
quality, task, segment_index, text``, quality being the source tier) and ``{gen}/post_summary.json`` (per task: requests, kept, drop reasons, finish reasons, output tokens).

``compare``: against the released synthetic records of the same documents (``--released``), per task:
documents with output, records per document, characters per record, and for diverse QA the share of our
segments that appear verbatim as released segments; plus unigram F1 between each released record and
the best-matching record we generated for the same document.

``score-input``: rows for ``sdg.py --mode score``: released outputs, turned back into the raw response the
generator would have written (prefix restored, QA pairs re-bulleted), for (document, task) pairs whose
segmentation is unambiguous (one segment, one released record; or diverse QA, whose records carry their
segment), plus the same number of our own raw responses for those documents.
"""

import argparse
import json
import logging
import random
import re
from collections import Counter, defaultdict

from rigging.filesystem.buckets import filesystem_for
from transformers import AutoTokenizer

from experiments.nemotron_repro.sdg import MODEL, MODEL_REVISION, read_jsonl, write_jsonl
from experiments.nemotron_repro.sdg_text import (
    DIVERSE_QA_PREFIX,
    TASKS,
    Task,
    Tokenizer,
    join_wikipedia,
    max_segment_tokens,
    postprocess,
    segments,
)

logger = logging.getLogger(__name__)

WORD = re.compile(r"\w+")


def unigram_f1(a: str, b: str) -> float:
    ca, cb = Counter(WORD.findall(a.lower())), Counter(WORD.findall(b.lower()))
    overlap = sum((ca & cb).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / sum(cb.values()), overlap / sum(ca.values())
    return 2 * precision * recall / (precision + recall)


def run_post(gen: str, tokenizer: Tokenizer, seed: int, final_output: str | None) -> None:
    rows = read_jsonl(f"{gen}/raw/*.jsonl.gz")
    rng = random.Random(seed)
    stats: dict[str, Counter] = defaultdict(Counter)
    finals: list[dict] = []
    wikipedia: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["request_id"]):
        task = Task(row["task"])
        s = stats[task]
        s["requests"] += 1
        s[f"finish:{row['finish_reason']}"] += 1
        s["output_tokens"] += row["output_tokens"]
        text, reason = postprocess(task, row["segment"], row["response"], tokenizer, rng)
        s[f"post:{reason}"] += 1
        if text is None:
            continue
        if task == Task.WIKIPEDIA:
            wikipedia[(row["id"], row["quality"])].append((row["segment_index"], text))
        else:
            finals.append(
                {"id": row["id"], "quality": row["quality"], "task": str(task), "segment_index": row["segment_index"], "text": text}
            )
    for (doc_id, quality), parts in wikipedia.items():
        joined = join_wikipedia([t for _, t in sorted(parts)], tokenizer)
        stats[Task.WIKIPEDIA]["documents_kept" if joined else "documents_under_length"] += 1
        if joined:
            finals.append({"id": doc_id, "quality": quality, "task": str(Task.WIKIPEDIA), "segment_index": 0, "text": joined})
    write_jsonl(final_output or f"{gen}/final.jsonl.gz", finals)
    summary = {str(t): dict(c) for t, c in stats.items()}
    fs, path = filesystem_for(f"{gen}/post_summary.json")
    with fs.open(path, "w") as f:
        f.write(json.dumps(summary, indent=1))
    logger.info("%s", json.dumps(summary, indent=1))


def run_compare(gen: str, released_url: str, docs_url: str, tokenizer: Tokenizer) -> None:
    ours = read_jsonl(f"{gen}/final.jsonl.gz")
    released = [r for r in read_jsonl(released_url) if r["nemotron_kind2"] != "actual"]
    docs = {d["id"]: d for d in read_jsonl(docs_url)}
    ours_by: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in ours:
        ours_by[(r["id"], r["task"])].append(r["text"])
    rel_by: dict[tuple[str, str], list[str]] = defaultdict(list)
    for r in {(r["nemotron_id"], r["nemotron_kind2"], r["text"]): r for r in released}.values():
        if r["nemotron_id"] in docs and r["nemotron_quality"] == docs[r["nemotron_id"]]["quality"]:
            rel_by[(r["nemotron_id"], r["nemotron_kind2"])].append(r["text"])
    limit = {task: max_segment_tokens(tokenizer, config) for task, config in TASKS.items()}
    report = {}
    for task in Task:
        for quality in ("high", "low"):
            ids = [i for i, d in docs.items() if d["quality"] == quality]
            o = [ours_by.get((i, str(task)), []) for i in ids]
            r = [rel_by.get((i, str(task)), []) for i in ids]
            if not any(o) and not any(r):
                continue
            f1 = [max(unigram_f1(x, y) for y in oo) for oo, rr in zip(o, r, strict=True) if oo for x in rr]
            entry = {
                "documents": len(ids),
                "ours_docs_with_output": sum(1 for x in o if x),
                "released_docs_with_output": sum(1 for x in r if x),
                "ours_records": sum(map(len, o)),
                "released_records": sum(map(len, r)),
                "ours_mean_chars": sum(len(t) for x in o for t in x) / max(1, sum(map(len, o))),
                "released_mean_chars": sum(len(t) for x in r for t in x) / max(1, sum(map(len, r))),
                "released_vs_ours_unigram_f1_mean": sum(f1) / max(1, len(f1)),
            }
            if task == Task.DIVERSE_QA:
                ours_segments = {(i, s) for i in ids for s in segments(docs[i]["text"], tokenizer, TASKS[task], limit[task])}
                rel_segments = [(i, t[: t.find("\n\nQuestion:")]) for i in ids for t in rel_by.get((i, str(task)), [])]
                entry["released_segments_reproduced"] = sum(1 for x in rel_segments if x in ours_segments) / max(1, len(rel_segments))
            report[f"{quality}/{task}"] = entry
    fs, path = filesystem_for(f"{gen}/compare.json")
    with fs.open(path, "w") as f:
        f.write(json.dumps(report, indent=1))
    logger.info("%s", json.dumps(report, indent=1))


def raw_response(task: Task, released_text: str, segment: str) -> list[tuple[str, str]]:
    """Plausible raw generator outputs for a released record, as (variant, text)."""
    if task == Task.DIVERSE_QA:
        pairs = released_text[len(segment) + 2 :].split("\n\n")
        return [("bulleted", DIVERSE_QA_PREFIX + "\n" + "\n".join(f"- {p}" for p in pairs))]
    if task == Task.DISTILL:
        return [("newline", f"Paraphrased Text:\n{released_text}"), ("space", f"Paraphrased Text: {released_text}")]
    if task == Task.WIKIPEDIA:
        prefix = "Here is a paraphrased version:"
        return [("newline", f"{prefix}\n{released_text}"), ("space", f"{prefix} {released_text}")]
    return [("as_released", released_text)]


def run_score_input(gen: str, released_url: str, docs_url: str, tokenizer: Tokenizer, output: str, limit_per_task: int) -> None:
    docs = {d["id"]: d for d in read_jsonl(docs_url)}
    released = {(r["nemotron_id"], r["nemotron_kind2"], r["text"]): r for r in read_jsonl(released_url) if r["nemotron_kind2"] != "actual"}
    rel_by: dict[tuple[str, str], list[str]] = defaultdict(list)
    for (doc_id, kind, text), r in released.items():
        if doc_id in docs and r["nemotron_quality"] == docs[doc_id]["quality"]:
            rel_by[(doc_id, kind)].append(text)
    raw = read_jsonl(f"{gen}/raw/*.jsonl.gz")
    raw_by: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in raw:
        raw_by[(r["id"], r["task"])].append(r)
    rows: list[dict] = []
    per_task: Counter = Counter()
    for (doc_id, kind), texts in sorted(rel_by.items()):
        task = Task(kind)
        if per_task[task] >= limit_per_task:
            continue
        config = TASKS[task]
        segs = segments(docs[doc_id]["text"], tokenizer, config, max_segment_tokens(tokenizer, config))
        if task == Task.DIVERSE_QA:
            pairs = [(t, t[: t.find("\n\nQuestion:")]) for t in texts]
            pairs = [(t, s) for t, s in pairs if s in segs]
        elif len(segs) == 1 and len(texts) == 1:
            pairs = [(texts[0], segs[0])]
        else:
            continue
        ours = [r for r in raw_by.get((doc_id, kind), []) if r["segment"] in {s for _, s in pairs}]
        for text, segment in pairs:
            for variant, continuation in raw_response(task, text, segment):
                rows.append({"request_id": f"{doc_id}:{kind}:released:{variant}", "task": kind, "source": f"released_{variant}", "segment": segment, "continuation": continuation})
        for r in ours:
            rows.append({"request_id": f"{r['request_id']}:ours", "task": kind, "source": "ours", "segment": r["segment"], "continuation": r["response"]})
        per_task[task] += 1
    write_jsonl(output, rows)
    logger.info("%d scoring rows: %s", len(rows), dict(per_task))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["post", "compare", "score-input"])
    parser.add_argument("--gen", required=True, help="sdg.py --output of a generate run")
    parser.add_argument("--released", help="released records of the input documents (jsonl.gz)")
    parser.add_argument("--docs", help="the generate run's input documents (jsonl.gz)")
    parser.add_argument("--output", help="score-input: output jsonl.gz")
    parser.add_argument("--final-output", help="post: where the final records go (default {gen}/final.jsonl.gz)")
    parser.add_argument("--limit-per-task", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    tokenizer = Tokenizer(AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION))
    if args.command == "post":
        run_post(args.gen, tokenizer, args.seed, args.final_output)
    elif args.command == "compare":
        run_compare(args.gen, args.released, args.docs, tokenizer)
    else:
        run_score_input(args.gen, args.released, args.docs, tokenizer, args.output, args.limit_per_task)


if __name__ == "__main__":
    main()
