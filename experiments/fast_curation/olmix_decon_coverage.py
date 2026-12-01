# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure how much of the Olmix-51 eval suite the shipped decon filter (decon v4, full-val) catches.

For every Olmix-51 task, each eval item's own text (its query, without few-shot exemplars, plus the
gold continuation) is scored as a standalone document with the exact functions the filter ran:
``decon_8m.removal_matches`` against the full-val bloom and the filter's drop sets (per-crawl +
global, pool df 1000 across 3+ crawls, StarCoderData df 100). Matched phrases are traced to the decon
eval records they came from through the bloom's hash -> eval id indexes.

Run in us-central2 (all inputs live there)::

    python -m experiments.fast_curation.olmix_decon_coverage
"""

import collections
import gzip
import json
import logging
import os

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath

from experiments.data_mixing.olmix_tasks import build_olmix_exact_tasks
from experiments.fast_curation.decon_8m import (
    MARK_NGRAM,
    POOL,
    DropSets,
    EvalSet,
    _bloom_path,
    _drop_hashes,
    _paths,
    removal_matches,
)
from experiments.fast_curation.decon_v4 import _bloom_hash, _extract_features, _load_bloom

logger = logging.getLogger(__name__)

OE_EVAL_TASKS = "gs://marin-us-central2/eval_datasets/olmo_in_loop_evals/oe_eval_tasks"
OUT = "gs://marin-us-central2/tmp/ttl=14d/olmix_decon_coverage"
# The shipped filter's boilerplate lists (summary.json of filter-full-val-pooldf1000-codedf100).
POOL_MIN_DF = 1000
CODE_MIN_DF = 100
FEWSHOT_DELIMITER = "\n\n"
TOP_SOURCES = 3


def _gold_requests(rows: list[dict]) -> dict[str, dict]:
    """One request per doc: the gold choice's request, with the item's query as its context's tail."""
    by_doc: dict[str, list[dict]] = collections.defaultdict(list)
    for row in rows:
        by_doc[str(row["doc_id"])].append(row)
    gold = {}
    for doc_id, reqs in by_doc.items():
        if len(reqs) > 1:
            # Multiple-choice: `idx` is the choice and `label` the gold choice. Some suites also carry
            # unconditioned requests whose context is not the item; keep the ones ending in the query.
            reqs = [r for r in reqs if isinstance(r.get("label"), int) and r.get("idx") == r["label"]]
            query = reqs[0]["doc"].get("query") if reqs else None
            if query:
                reqs = [r for r in reqs if r["request"]["context"].endswith(query)]
        if not reqs:
            raise ValueError(f"no gold request for doc {doc_id}")
        gold[doc_id] = reqs[0]
    return gold


def _item_prompt(req: dict) -> str:
    """The item's own prompt: the doc's query, else the context's last few-shot-delimited segment."""
    doc, context = req["doc"], req["request"]["context"]
    query = doc.get("query")
    if query and context.endswith(query):
        return query
    if "text" in doc and "code" in doc:  # (MT-)MBPP: the task statement; the context wraps it in a template
        return doc["text"]
    return context.rsplit(FEWSHOT_DELIMITER, 1)[-1]


def _task_items(task_variant: str) -> list[tuple[str, str, str]]:
    """(doc_id, prompt, prompt + gold continuation) for every eval item of one staged Olmix task."""
    path = f"{OE_EVAL_TASKS}/{task_variant}/requests.jsonl.gz"
    with StoragePath(path).open("rb") as raw, gzip.open(raw, "rt", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    items = []
    for doc_id, req in sorted(_gold_requests(rows).items()):
        prompt = _item_prompt(req)
        items.append((doc_id, prompt, prompt + req["request"]["continuation"]))
    return items


def _hashes(text: str) -> set[int]:
    return {_bloom_hash(f) for f in _extract_features(text, MARK_NGRAM)}


def _eval_sources(index_paths: list[str], wanted: set[int]) -> dict[int, set[str]]:
    """hash -> decon eval sources (eval id without its record number) for every wanted hash."""
    want = pa.array(sorted(wanted), type=pa.uint64())
    out: dict[int, set[str]] = collections.defaultdict(set)
    for path in index_paths:
        with StoragePath(path).open("rb") as fh:
            pf = pq.ParquetFile(fh)
            for i in range(pf.metadata.num_row_groups):
                t = pf.read_row_group(i)
                t = t.filter(pc.is_in(t["hash"], value_set=want))
                for h, eval_id in zip(t["hash"].to_pylist(), t["eval_id"].to_pylist(), strict=True):
                    out[h].add(eval_id.rsplit("-", 1)[0])
                logger.info("index %s row group %d/%d", os.path.basename(path), i + 1, pf.metadata.num_row_groups)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    os.nice(19)
    tasks = build_olmix_exact_tasks(include_mmlu=True)
    assert len(tasks) == 51, len(tasks)
    bf = _load_bloom(_bloom_path(POOL, EvalSet.FULL_VAL))
    drop = _drop_hashes(POOL, EvalSet.FULL_VAL, DropSets.PER_CRAWL, pool_min_df=POOL_MIN_DF, code_min_df=CODE_MIN_DF)
    logger.info("bloom loaded; %d drop hashes", len(drop))

    per_task, task_hits = {}, {}
    examples = {}
    for tv in tasks:
        items = _task_items(tv)
        n = len(items)
        any_hit = any_hit_nondrop = flagged = flagged_prompt = no_features = 0
        hits: collections.Counter[int] = collections.Counter()
        missed = []
        for doc_id, prompt, full in items:
            hs = _hashes(full)
            if not hs:
                no_features += 1
            in_bf = {h for h in hs if h in bf}
            any_hit += bool(in_bf)
            any_hit_nondrop += bool(in_bf - drop)
            hits.update(in_bf)
            m = removal_matches(full, bf, drop)
            flagged += bool(m)
            flagged_prompt += bool(removal_matches(prompt, bf, drop))
            if not m and len(missed) < 3:
                missed.append(full[-400:])
        per_task[tv] = {
            "items": n,
            "no_features": no_features,
            "any_13gram_in_bloom": any_hit,
            "any_non_boilerplate_13gram_in_bloom": any_hit_nondrop,
            "flagged_item_with_gold": flagged,
            "flagged_prompt_only": flagged_prompt,
        }
        task_hits[tv] = hits
        examples[tv] = missed
        logger.info("%s %s", tv, per_task[tv])

    wanted = set().union(*task_hits.values())
    p = _paths(POOL)
    sources = _eval_sources([p["index"], p["val_index"]], wanted)
    for tv, hits in task_hits.items():
        src: collections.Counter[str] = collections.Counter()
        for h, c in hits.items():
            for s in sources.get(h, ()):
                src[s] += c
        per_task[tv]["top_sources"] = src.most_common(TOP_SOURCES)
        per_task[tv]["hit_hashes_without_index_entry"] = sum(1 for h in hits if h not in sources)

    with StoragePath(f"{OUT}/coverage.json").open("w") as fh:
        json.dump(per_task, fh, indent=1)
    with StoragePath(f"{OUT}/missed_examples.json").open("w") as fh:
        json.dump(examples, fh, indent=1)
    logger.info("wrote %s", OUT)


if __name__ == "__main__":
    main()
