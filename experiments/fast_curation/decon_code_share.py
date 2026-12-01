# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure what share of code-bearing docs a finished decon filter removed.

Samples random pool files, classifies every doc (contains Python / contains any fenced code /
all), and checks it against that file's removed-doc sidecar from the filter run. Reports doc and
character removal rates per class, exactly, for the sampled files.
"""

import argparse
import concurrent.futures
import json
import logging
import os
import random
import re

import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath

import experiments.fast_curation.decon_8m as d8

logger = logging.getLogger(__name__)

PYTHON_LINE = re.compile(r"^\s*(?:import \w|from [\w.]+ import |def \w+\(|class \w+[(:])", re.M)
PYTHON_FENCE = re.compile(r"^```\s*(?:python|py)\b", re.M | re.I)
ANY_FENCE = re.compile(r"^```", re.M)
MIN_PYTHON_LINES = 2


def classify(text: str) -> tuple[bool, bool]:
    """(contains Python, contains any fenced code block)."""
    python = bool(PYTHON_FENCE.search(text)) or len(PYTHON_LINE.findall(text)) >= MIN_PYTHON_LINES
    return python, python or bool(ANY_FENCE.search(text))


def _file_stats(args: tuple[str, str]) -> dict:
    input_path, sidecar = args
    removed = set(pq.read_table(StoragePath(sidecar).open("rb").open(), columns=["doc_id"]).column(0).to_pylist())
    stats = {k: [0, 0, 0, 0] for k in ("python", "code", "all")}  # docs, removed docs, chars, removed chars
    for record in d8._read_jsonl(input_path):
        python, code = classify(record["text"])
        gone = record[d8.DEFAULT_ID_FIELD] in removed
        n = len(record["text"])
        for key, hit in (("python", python), ("code", code), ("all", True)):
            if hit:
                s = stats[key]
                s[0] += 1
                s[1] += gone
                s[2] += n
                s[3] += n * gone
    return stats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-set", type=d8.EvalSet, required=True)
    ap.add_argument("--pool-drop-min-df", type=int)
    ap.add_argument("--code-drop-min-df", type=int)
    ap.add_argument("--files", type=int, default=300)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    p = d8._paths(d8.POOL)
    f = d8._filter_paths(d8.POOL, a.eval_set, d8._extras_suffix(a.pool_drop_min_df, a.code_drop_min_df))
    files = random.Random(7).sample(d8._input_files(p["input"]), a.files)
    pairs = [(x, f"{f['removed_parts']}/{os.path.basename(x).removesuffix(d8.INPUT_SUFFIX)}.parquet") for x in files]
    total = {k: [0, 0, 0, 0] for k in ("python", "code", "all")}
    with concurrent.futures.ProcessPoolExecutor(32) as ex:
        for stats in ex.map(_file_stats, pairs):
            for k, v in stats.items():
                total[k] = [x + y for x, y in zip(total[k], v, strict=True)]
    report = {
        "filter_run": f["removed"],
        "sampled_files": len(files),
        "classes": {
            k: {
                "docs": v[0],
                "removed_docs": v[1],
                "removed_doc_share": v[1] / max(v[0], 1),
                "chars": v[2],
                "removed_char_share": v[3] / max(v[2], 1),
            }
            for k, v in total.items()
        },
    }
    with StoragePath(a.out).open("w") as fh:
        json.dump(report, fh, indent=1)
    logger.info("code share: %s", json.dumps(report["classes"]))


if __name__ == "__main__":
    main()
