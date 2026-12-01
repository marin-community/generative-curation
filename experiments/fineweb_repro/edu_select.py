# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build FineWeb-Edu and FineWeb-Edu-score-2 from the deduplicated FineWeb reproduction and its edu scores.

FineWeb-Edu is FineWeb (after dedup and PII) filtered to ``int_score >= 3``, and fineweb-edu-score-2 to
``int_score >= 2``, with ``score`` and ``int_score`` added to each document. ``edu.py --inputs-prefix``
writes scores in input order, so each dump's documents and scores are zipped line by line, with ids
checked. Writes ``{ROOT}/edu_final/<variant>/<dump>/00000.jsonl.gz`` and ``{ROOT}/edu2_final/...``::

    uv run iris --cluster marin job run --region us-central2 --cpu 8 --memory 32GB \\
        --enable-extra-resources --no-wait --job-name fineweb-repro-edu-select -- \\
        python -m experiments.fineweb_repro.edu_select --variant t164_pre133
"""

import argparse
import gzip
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

from rigging.filesystem.buckets import filesystem_for

from experiments.fineweb_repro.base import ROOT, SUCCESS, write_marker

logger = logging.getLogger(__name__)

THRESHOLDS = {"edu_final": 3, "edu2_final": 2}


def select_dump(variant: str, dump: str) -> dict[str, int]:
    docs_url = f"{ROOT}/final/{variant}/{dump}/00000.jsonl.gz"
    scores_url = f"{ROOT}/edu/{variant}/{dump}/00000.scores.jsonl.gz"
    docs_fs, docs_path = filesystem_for(docs_url)
    scores_fs, scores_path = filesystem_for(scores_url)
    counts = {"docs": 0, **{name: 0 for name in THRESHOLDS}}
    with ExitStack() as stack:
        docs = stack.enter_context(gzip.open(stack.enter_context(docs_fs.open(docs_path, "rb")), "rt"))
        scores = stack.enter_context(gzip.open(stack.enter_context(scores_fs.open(scores_path, "rb")), "rt"))
        outputs = {}
        for name in THRESHOLDS:
            fs, path = filesystem_for(f"{ROOT}/{name}/{variant}/{dump}/00000.jsonl.gz")
            outputs[name] = stack.enter_context(gzip.open(stack.enter_context(fs.open(path, "wb")), "wt"))
        for doc_line, score_line in zip(docs, scores, strict=True):
            doc, score = json.loads(doc_line), json.loads(score_line)
            if doc["id"] != score["id"]:
                raise ValueError(f"{dump}: document {doc['id']} scored as {score['id']}")
            counts["docs"] += 1
            doc["metadata"] |= {"score": score["score"], "int_score": score["int_score"]}
            for name, threshold in THRESHOLDS.items():
                if score["int_score"] >= threshold:
                    outputs[name].write(json.dumps(doc, ensure_ascii=False) + "\n")
                    counts[name] += 1
    for name in THRESHOLDS:
        write_marker(f"{ROOT}/{name}/{variant}/{dump}", {"variant": variant, "dump": dump, **counts})
    return counts


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    fs, path = filesystem_for(f"{ROOT}/final/{args.variant}")
    dumps = sorted(p.split("/")[-2] for p in fs.glob(f"{path}/*/{SUCCESS}"))
    done_fs, done_path = filesystem_for(f"{ROOT}/edu2_final/{args.variant}")
    done = {p.split("/")[-2] for p in done_fs.glob(f"{done_path}/*/{SUCCESS}")}
    todo = [d for d in dumps if d not in done]
    logger.info("%d deduplicated dumps, %d to select", len(dumps), len(todo))
    with ThreadPoolExecutor(args.workers) as pool:
        for dump, counts in zip(todo, pool.map(lambda d: select_dump(args.variant, d), todo), strict=True):
            logger.info("%s: %s", dump, counts)


if __name__ == "__main__":
    main()
