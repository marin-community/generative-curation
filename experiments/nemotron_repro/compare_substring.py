# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the dedup stages against the release: released documents vs this reproduction after substring dedup.

NVIDIA deduplicated over a far larger scope (every snapshot for fuzzy dedup, an eighth of them for substring
dedup) that contains this pool, so what this reproduction removes should be a subset of what they removed:

- a released document should not be a duplicate here (``dedup.py`` status ``exact_dup``/``fuzzy_dup``) unless
  its cluster's kept member is not in the release (they kept a different copy);
- its released text should be our substring-stage text minus further deletions (``consistent``); text the
  release has but we removed (``over_removed``) would mean our window counting removes more than theirs.

Writes ``{ROOT}/compare/<name>.json``.
"""

import argparse
import json
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for

from experiments.fineweb_repro.base import pilot_selection, warc_key, warc_paths
from experiments.nemotron_repro.compare_extract import deleted_spans, span_bucket
from experiments.nemotron_repro.extract import ROOT
from experiments.nemotron_repro.released import read_jsonl

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--released", required=True)
    parser.add_argument("--variant", default="s2408")
    parser.add_argument("--dedup-name", required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--name", required=True)
    args = parser.parse_args()

    released = {
        r["nemotron_id"]: r
        for r in read_jsonl(f"{ROOT}/released/{args.released}.jsonl.gz")
        if r["nemotron_kind2"] == "actual" and r["match"] != "url"
    }
    fs, path = filesystem_for(f"{ROOT}/dedup/{args.variant}/{args.dedup_name}.parquet")
    with fs.open(path, "rb") as f:
        dedup = pq.read_table(f, columns=["id", "status"])
    status = dict(zip(dedup["id"].to_pylist(), dedup["status"].cast(pa.string()).to_pylist(), strict=True))
    warcs = pilot_selection(warc_paths()) if args.pilot else warc_paths()
    ours: dict[str, str] = {}
    with ThreadPoolExecutor(16) as pool:
        for rows in pool.map(lambda w: read_jsonl(f"{ROOT}/substring/{args.variant}/{warc_key(w)}.jsonl.gz"), warcs):
            ours.update((r["id"], r["text"]) for r in rows)

    outcomes: Counter = Counter()
    spans: Counter = Counter()
    for doc_id, r in released.items():
        text = ours.get(doc_id)
        if text is None:
            outcomes[f"not_in_ours:{status.get(doc_id, 'not_english_or_empty')}"] += 1
        elif text == r["text"]:
            outcomes["exact"] += 1
        else:
            deleted = deleted_spans(text, r["text"])
            if deleted is None:
                outcomes["over_removed_or_other"] += 1
            else:
                outcomes["consistent"] += 1
                for n in deleted:
                    spans[span_bucket(n)] += 1
    summary = {
        "released_organic": len(released),
        "outcomes": dict(outcomes.most_common()),
        "further_deleted_span_bytes": dict(spans),
    }
    out_fs, out_path = filesystem_for(f"{ROOT}/compare/{args.name}.json")
    with out_fs.open(out_path, "w") as f:
        f.write(json.dumps(summary, indent=1))
    logger.info("%s", json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
