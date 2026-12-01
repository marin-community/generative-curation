# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 6 of the Nemotron-CC reproduction, per WARC: quality labels and the low-tier heuristic filter.

For each document of ``substring/<variant>/<warc key>.jsonl.gz``: the two edu classifiers' scores (from
``fineweb_repro/edu.py`` run over the substring tree), DCLM's fastText score (computed here), the ensemble
bucket under ``--thresholds`` (``calibration/thresholds.json``, ``fitted`` or ``percentile``), and its label.

The release shows where NeMo Curator's heuristic cascade (``heuristics.py``) and the KenLM perplexity cap
(``kenlm_probe.PERPLEXITY_CAP``, perplexities from ``kenlm_probe.py`` over the substring tree) applied:
released Low and Medium-Low documents almost never fail them (heuristics: 2/10,184 and 5/13,980 on
CC-MAIN-2013-20) while 9-30% of released Medium/Medium-High/High documents fail the heuristics and their
perplexities run past 10,000. So documents in buckets 0..11 that fail either are removed; for every other
document both outcomes are recorded (``heuristics``, ``perplexity``), because High documents feed the
synthetic tasks only if they pass both (98.6% agreement with which released High documents have
synthetic data).

Output ``{ROOT}/final/<variant>/organic/<warc key>.jsonl.gz`` (the organic part of the corpus): ``id, url, text,
bucket, label, heuristics``
(first failing filter or null), ``perplexity`` and the three scores. Removed documents are counted, not
written. The synthetic-data inputs (``sdg.sdg_tier``) also go to ``{ROOT}/sdg_input/<variant>/<warc key>.jsonl.gz``
(``id, text, label, heuristics, perplexity``), a small fraction of the corpus for the TPU jobs to read.
"""

import argparse
import gzip
import json
import logging
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import fasttext
import numpy as np
from huggingface_hub import hf_hub_download
from rigging.filesystem.buckets import filesystem_for

from experiments.fineweb_repro.base import dump_of, pilot_selection, warc_key, warc_paths
from experiments.nemotron_repro.extract import ROOT
from experiments.nemotron_repro.heuristics import HeuristicCascade
from experiments.nemotron_repro.kenlm_probe import PERPLEXITY_CAP
from experiments.nemotron_repro.nemotron_runtime import assemble_nemo_curator
from experiments.nemotron_repro.quality import (
    CLASSIFIERS,
    FASTTEXT_FILE,
    FASTTEXT_REPO,
    FASTTEXT_REVISION,
    FILTERED_BUCKETS,
    Thresholds,
    fasttext_score,
    labels_of,
)
from experiments.nemotron_repro.sdg import sdg_tier
from experiments.nemotron_repro.substring import eighth_of

logger = logging.getLogger(__name__)

WORKDIR = Path("/app/nemotron_labels_work")
_STATE: dict = {}


def _init(thresholds: dict[str, list[float]], nemo_curator_root: Path) -> None:
    _STATE["model"] = fasttext.load_model(hf_hub_download(FASTTEXT_REPO, FASTTEXT_FILE, revision=FASTTEXT_REVISION))
    _STATE["heuristics"] = HeuristicCascade(nemo_curator_root)
    _STATE["thresholds"] = Thresholds(thresholds)


def read_rows(url: str) -> list[dict]:
    fs, path = filesystem_for(url)
    with fs.open(path, "rb") as f, gzip.open(f, "rt", encoding="utf-8") as g:
        return [json.loads(line) for line in g]


def label_warc(variant: str, edu_prefix: str, warc_path: str) -> Counter:
    key = warc_key(warc_path)
    docs = read_rows(f"{ROOT}/substring/{variant}/{key}.jsonl.gz")
    perplexity = {r["id"]: r["perplexity"] for r in read_rows(f"{ROOT}/kenlm/{variant}/{key}.jsonl.gz")}
    edu = {
        name: {r["id"]: r["score"] for r in read_rows(f"{edu_prefix}/{name}/{key}.scores.jsonl.gz")}
        for name in ("nemotron", "mixtral")
    }
    counts: Counter = Counter()
    rows = []
    for doc in docs:
        ft = fasttext_score(_STATE["model"], doc["text"])
        if ft is None:
            # NeMo Curator's fastText classifier would fail on such a document; it has no tokens to classify.
            counts["no_fasttext_tokens"] += 1
            continue
        scores = {
            "nemotron": min(5.0, max(0.0, edu["nemotron"][doc["id"]])),
            "mixtral": min(5.0, max(0.0, edu["mixtral"][doc["id"]])),
            "fasttext": ft,
        }
        bucket = int(_STATE["thresholds"].buckets({c: np.asarray([scores[c]]) for c in CLASSIFIERS})[0])
        label = str(labels_of(np.asarray([bucket]))[0])
        failure = _STATE["heuristics"].first_failure(doc["text"])
        ppl = perplexity[doc["id"]]
        counts[f"label:{label}"] += 1
        if bucket in FILTERED_BUCKETS and (failure is not None or ppl > PERPLEXITY_CAP):
            counts[f"removed:{label}:{'heuristics' if failure is not None else 'perplexity'}"] += 1
            continue
        rows.append(
            {
                **doc,
                "bucket": bucket,
                "label": label,
                "heuristics": failure,
                "perplexity": ppl,
                **{f"score_{c}": s for c, s in scores.items()},
            }
        )
    write_rows(f"{ROOT}/final/{variant}/organic/{key}.jsonl.gz", rows)
    sdg_rows = [
        {k: row[k] for k in ("id", "text", "label", "heuristics", "perplexity")}
        for row in rows
        if sdg_tier(row) is not None
    ]
    counts["sdg_input"] += len(sdg_rows)
    write_rows(f"{ROOT}/sdg_input/{variant}/{key}.jsonl.gz", sdg_rows)
    return counts


def write_rows(url: str, rows: list[dict]) -> None:
    fs, path = filesystem_for(url)
    with fs.open(path, "wb") as f, gzip.open(f, "wt", encoding="utf-8") as g:
        for row in rows:
            g.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="s2408")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--edu-prefix", required=True, help="edu.py --output-prefix parent (one dir per classifier)")
    parser.add_argument("--thresholds", choices=["fitted", "percentile"], default="fitted")
    parser.add_argument("--eighths", type=int, nargs="+", help="only WARCs of these substring-dedup eighths")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()

    fs, path = filesystem_for(f"{ROOT}/calibration/thresholds.json")
    with fs.open(path) as f:
        thresholds = json.load(f)[args.thresholds]
    warcs = pilot_selection(warc_paths()) if args.pilot else warc_paths()
    if args.eighths is not None:
        warcs = [w for w in warcs if eighth_of(dump_of(w)) in args.eighths]
    warcs = warcs[args.shard :: args.num_shards]
    totals: Counter = Counter()
    # Assemble once here: workers fetching into the same directory concurrently read each other's partial files.
    nemo_curator_root = assemble_nemo_curator(WORKDIR / "nemo_curator_src").resolve()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(thresholds, nemo_curator_root)) as pool:
        futures = [pool.submit(label_warc, args.variant, args.edu_prefix, w) for w in warcs]
        for done, future in enumerate(as_completed(futures), start=1):
            totals.update(future.result())
            if done % 20 == 0 or done == len(futures):
                logger.info("[%d/%d] %s", done, len(futures), dict(sorted(totals.items())))


if __name__ == "__main__":
    main()
