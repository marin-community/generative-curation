# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Collect the released Nemotron-CC records (organic and synthetic) that come from a set of WARCs.

``RELEASE_JOIN`` holds every Nemotron-CC v1 record whose source URL is in one of the 10,364 WARCs
(``experiments/baseline_collection/filter_nemotron.py``): ``text, url, nemotron_quality, nemotron_kind,
nemotron_kind2, nemotron_id``. Membership in the selected WARCs comes from this reproduction's own
``records.jsonl.gz`` (every response record of each WARC), so the join can be checked two ways:
by ``nemotron_id`` against WARC-Record-IDs and by URL. Output: ``{ROOT}/released/<name>.jsonl.gz`` with
``warc_key`` and ``match`` ("id", "url" or "both") added, and ``<name>.summary.json``.
"""

import argparse
import gzip
import json
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from rigging.filesystem.buckets import filesystem_for

from experiments.fineweb_repro.base import dump_of, pilot_selection, warc_key, warc_paths
from experiments.nemotron_repro.extract import ROOT

logger = logging.getLogger(__name__)

RELEASE_JOIN = "gs://marin-us-central2/filtered/dclm_400m_1x_10k_nemotron_full-96bad9"


def read_jsonl(url: str) -> list[dict]:
    fs, path = filesystem_for(url)
    with fs.open(path, "rb") as f, gzip.open(f, "rt", encoding="utf-8") as g:
        return [json.loads(line) for line in g if line.strip()]


def warc_membership(variant: str, warcs: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    """(record id -> warc key, url -> warc key) over every response record of ``warcs``."""
    by_id: dict[str, str] = {}
    by_url: dict[str, str] = {}

    def load(warc_path: str) -> tuple[str, list[dict]]:
        return warc_key(warc_path), read_jsonl(f"{ROOT}/extract/{variant}/{warc_key(warc_path)}/records.jsonl.gz")

    with ThreadPoolExecutor(16) as pool:
        for key, rows in pool.map(load, warcs):
            for row in rows:
                by_id[row["warc_record_id"]] = key
                by_url.setdefault(row["url"], key)
    return by_id, by_url


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--variant", default="s2408", help="Whose records.jsonl.gz defines WARC membership.")
    parser.add_argument("--name", required=True)
    args = parser.parse_args()

    warcs = pilot_selection(warc_paths()) if args.pilot else warc_paths()
    dumps = sorted({dump_of(w) for w in warcs})
    by_id, by_url = warc_membership(args.variant, warcs)
    logger.info("%d WARCs, %d dumps, %d response records", len(warcs), len(dumps), len(by_id))

    fs, root = filesystem_for(RELEASE_JOIN)
    files = sorted(p for d in dumps for p in fs.glob(f"{root}/{d}-*.jsonl.gz"))
    logger.info("%d release-join files", len(files))
    counts: Counter[str] = Counter()
    out_fs, out_path = filesystem_for(f"{ROOT}/released/{args.name}.jsonl.gz")
    with out_fs.open(out_path, "wb") as raw, gzip.open(raw, "wt", encoding="utf-8") as out:
        with ThreadPoolExecutor(32) as pool:
            for rows in pool.map(lambda p: read_jsonl(f"gs://{p}"), files):
                for row in rows:
                    id_key, url_key = by_id.get(row["nemotron_id"]), by_url.get(row["url"])
                    if id_key is None and url_key is None:
                        continue
                    match = "both" if id_key and url_key else ("id" if id_key else "url")
                    kind = f"{row['nemotron_quality']}/{row['nemotron_kind2']}"
                    counts[f"match:{match}"] += 1
                    counts[f"kind:{kind}"] += 1
                    if id_key and url_key and id_key != url_key:
                        counts["id_url_warc_disagree"] += 1
                    out.write(json.dumps({**row, "warc_key": id_key or url_key, "match": match}) + "\n")
    summary = {"warcs": len(warcs), "dumps": dumps, "records": len(by_id), "counts": dict(sorted(counts.items()))}
    with out_fs.open(out_path.replace(".jsonl.gz", ".summary.json"), "w") as f:
        f.write(json.dumps(summary, indent=1))
    logger.info("%s", json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
