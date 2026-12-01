# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the HF task layout of ``dedup.py`` against a single-task dedup of the same dump.

Duplicate pairs depend only on document text, so both layouts must see the same documents and
remove the same number; only which member of a cluster is kept may change. A document kept by one
layout and removed by the other must therefore have a near-duplicate among the documents with the
opposite flip. Misaligned document ids would instead remove unrelated documents. Writes
``{ROOT}/compare/dedup_layout_check_<dump>.json``::

    uv run iris --cluster marin job run --region us-central2 --cpu 4 --memory 32GB \\
        --enable-extra-resources --no-wait --job-name fineweb-repro-dedup-layout-check -- \\
        python -m experiments.fineweb_repro.dedup_layout_check --dump CC-MAIN-2016-18
"""

import argparse
import collections
import gzip
import json
import logging
import random

from rigging.filesystem.buckets import filesystem_for

from experiments.fineweb_repro.base import ROOT

logger = logging.getLogger(__name__)

REFERENCE = f"{ROOT}/validation/dedup_tasks1"
SHINGLE = 5
SAMPLE = 2000
NEAR_DUPLICATE_JACCARD = 0.5


def _docs(url: str) -> dict[str, str]:
    fs, path = filesystem_for(url)
    with fs.open(path, "rb") as raw, gzip.open(raw, "rt") as f:
        return {(row := json.loads(line))["id"]: row["text"] for line in f}


def _shingles(text: str) -> set[int]:
    words = text.lower().split()
    return {hash(" ".join(words[i : i + SHINGLE])) for i in range(max(1, len(words) - SHINGLE + 1))}


def best_jaccard(queries: dict[str, str], candidates: dict[str, str]) -> list[float]:
    """For each query, the highest shingle Jaccard to any candidate."""
    candidate_shingles = {doc_id: _shingles(text) for doc_id, text in candidates.items()}
    index: dict[int, list[str]] = collections.defaultdict(list)
    for doc_id, shingles in candidate_shingles.items():
        for shingle in shingles:
            index[shingle].append(doc_id)
    best = []
    for text in queries.values():
        shingles = _shingles(text)
        shared = collections.Counter(doc_id for s in shingles for doc_id in index.get(s, ()))
        best.append(
            max(
                (n / len(shingles | candidate_shingles[doc_id]) for doc_id, n in shared.items()),
                default=0.0,
            )
        )
    return best


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dump", required=True)
    parser.add_argument("--variant", default="t164_pre133")
    args = parser.parse_args()
    suffix = f"{args.variant}/{args.dump}/00000.jsonl.gz"
    new_all, ref_all = _docs(f"{ROOT}/final_nodedup/{suffix}"), _docs(f"{REFERENCE}/final_nodedup/{suffix}")
    new_kept, ref_kept = set(_docs(f"{ROOT}/final/{suffix}")), set(_docs(f"{REFERENCE}/final/{suffix}"))
    new_removed, ref_removed = set(new_all) - new_kept, set(ref_all) - ref_kept
    only_new, only_ref = sorted(new_removed - ref_removed), sorted(ref_removed - new_removed)
    rng = random.Random(0)
    sample = rng.sample(only_new, min(SAMPLE, len(only_new)))
    jaccards = best_jaccard({d: new_all[d] for d in sample}, {d: new_all[d] for d in only_ref})
    result = {
        "dump": args.dump,
        "same_documents": set(new_all) == set(ref_all),
        "docs": len(new_all),
        "removed_new": len(new_removed),
        "removed_reference": len(ref_removed),
        "removed_both": len(new_removed & ref_removed),
        "removed_only_new": len(only_new),
        "removed_only_reference": len(only_ref),
        "flip_sample": len(sample),
        "flip_sample_with_near_duplicate": sum(j >= NEAR_DUPLICATE_JACCARD for j in jaccards),
        "flip_sample_jaccard_mean": sum(jaccards) / len(jaccards) if jaccards else None,
    }
    logger.info("%s", json.dumps(result))
    fs, path = filesystem_for(f"{ROOT}/compare/dedup_layout_check_{args.dump}.json")
    with fs.open(path, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
