# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Source URLs of the synthetic-data input documents, one ``{id, url}`` file per WARC.

``labels.py`` writes the SDG inputs (``{ROOT}/sdg_input/<variant>/<warc key>.jsonl.gz``) without the url, but the
organic rows of the same WARC (``{ROOT}/final/<variant>/organic/<warc key>.jsonl.gz``) carry it, and every SDG
input is one of them. The synthetic grid labels a generated record's topic from its source page's url plus the
generated text (WebOrganizer's ``{url}\\n\\n{text}`` input), so ``export_grid_synth.py`` joins these files back in.
Keys already written are skipped. Run in us-central2, where both trees live, writing to us-west4::

    python -m experiments.nemotron_repro.sdg_urls \\
        --output gs://marin-us-west4/tmp/ttl=30d/nemotron_repro/sdg_urls/s2408 --part 0 --parts 4
"""

import argparse
import gzip
import json
import logging
from concurrent.futures import ProcessPoolExecutor

from rigging.filesystem.buckets import filesystem_for

from experiments.nemotron_repro.extract import ROOT

logger = logging.getLogger(__name__)

VARIANT = "s2408"


def read_rows(url: str) -> list[dict]:
    fs, path = filesystem_for(url)
    with fs.open(path, "rb") as f, gzip.open(f, "rt", encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


def write_urls(key: str, output: str) -> int:
    """Write ``{output}/<key>.jsonl.gz`` with the url of each SDG input of WARC ``key``; returns its row count."""
    ids = [r["id"] for r in read_rows(f"{ROOT}/sdg_input/{VARIANT}/{key}.jsonl.gz")]
    urls = {r["id"]: r["url"] for r in read_rows(f"{ROOT}/final/{VARIANT}/organic/{key}.jsonl.gz")}
    missing = [i for i in ids if i not in urls]
    if missing:
        raise ValueError(f"{key}: {len(missing)} SDG inputs have no organic row, e.g. {missing[:3]}")
    fs, path = filesystem_for(f"{output}/{key}.jsonl.gz")
    with fs.open(path, "wb") as raw, gzip.open(raw, "wt", encoding="utf-8") as out:
        for i in ids:
            out.write(json.dumps({"id": i, "url": urls[i]}, ensure_ascii=False) + "\n")
    return len(ids)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    in_fs, in_root = filesystem_for(f"{ROOT}/sdg_input/{VARIANT}")
    keys = sorted(p[len(in_root) + 1 :].removesuffix(".jsonl.gz") for p in in_fs.glob(f"{in_root}/**/*.jsonl.gz"))
    out_fs, out_root = filesystem_for(args.output)
    done = {p[len(out_root) + 1 :].removesuffix(".jsonl.gz") for p in out_fs.glob(f"{out_root}/**/*.jsonl.gz")}
    todo = [k for k in keys[args.part :: args.parts] if k not in done]
    logger.info("%d WARCs, part %d/%d: %d to write", len(keys), args.part, args.parts, len(todo))
    rows = 0
    with ProcessPoolExecutor(args.workers) as pool:
        for i, n in enumerate(pool.map(write_urls, todo, [args.output] * len(todo), chunksize=8)):
            rows += n
            if i % 500 == 0:
                logger.info("%d/%d WARCs, %d urls", i + 1, len(todo), rows)
    logger.info("URLS COMPLETE part %d/%d: %d WARCs, %d urls", args.part, args.parts, len(todo), rows)


if __name__ == "__main__":
    main()
