# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""llama3 token counts of the reproduced corpus, by part: organic per label, synthetic per (tier, task).

Reads ``{ROOT}/final/<variant>/organic/<warc key>.jsonl.gz`` (``--pilot``: the pilot WARCs only) and every
``--synthetic-glob`` file, tokenizes with the curation baselines' tokenizer in ``--workers`` processes, and
writes ``{ROOT}/compare/<name>.json``.
"""

import argparse
import gzip
import json
import logging
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from rigging.filesystem.buckets import filesystem_for
from transformers import AutoTokenizer

from experiments.fineweb_repro.base import pilot_selection, warc_key, warc_paths
from experiments.nemotron_repro.extract import ROOT

logger = logging.getLogger(__name__)

TOKENIZER = "meta-llama/Meta-Llama-3.1-8B"
_TOKENIZER: dict = {}


def _count(url: str, part_of) -> Counter:
    if "tokenizer" not in _TOKENIZER:
        _TOKENIZER["tokenizer"] = AutoTokenizer.from_pretrained(TOKENIZER)
    tokenizer = _TOKENIZER["tokenizer"]
    fs, path = filesystem_for(url)
    with fs.open(path, "rb") as f, gzip.open(f, "rt", encoding="utf-8") as g:
        rows = [json.loads(line) for line in g]
    counts: Counter = Counter()
    for start in range(0, len(rows), 1000):
        batch = rows[start : start + 1000]
        for row, ids in zip(batch, tokenizer([r["text"] for r in batch], add_special_tokens=False)["input_ids"], strict=True):
            part = part_of(row)
            counts[f"tokens:{part}"] += len(ids)
            counts[f"docs:{part}"] += 1
    return counts


def organic_part(row: dict) -> str:
    return f"organic/{row['label']}"


def synthetic_part(row: dict) -> str:
    return f"synthetic/{row['quality']}/{row['task']}"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="s2408")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--synthetic-glob", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    warcs = pilot_selection(warc_paths()) if args.pilot else warc_paths()
    organic = [f"{ROOT}/final/{args.variant}/organic/{warc_key(w)}.jsonl.gz" for w in warcs]
    fs, pattern = filesystem_for(args.synthetic_glob)
    synthetic = [f"gs://{p}" for p in sorted(fs.glob(pattern))]
    totals: Counter = Counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for counts in pool.map(_count, organic + synthetic, [organic_part] * len(organic) + [synthetic_part] * len(synthetic)):
            totals.update(counts)
    summary = {
        "organic_tokens": sum(v for k, v in totals.items() if k.startswith("tokens:organic")),
        "synthetic_tokens": sum(v for k, v in totals.items() if k.startswith("tokens:synthetic")),
        "parts": dict(sorted(totals.items())),
    }
    out_fs, out_path = filesystem_for(f"{ROOT}/compare/{args.name}.json")
    with out_fs.open(out_path, "w") as f:
        f.write(json.dumps(summary, indent=1))
    logger.info("%s", json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
